//! Canonical fixed-point cleanup for a creature a caller has just cut into
//! (Issue #589).
//!
//! Every prune operation in the fleet — remove a hidden neuron (Issue #590),
//! remove one typed synapse (Issue #591) — leaves the same wreckage behind:
//! feeders nothing reads any more, a hidden neuron with nothing left to sum, a
//! support constant no edge names, an `IF` short a role, and a neuron list no
//! longer in the order the forward pass reads. [`cleanup_creature`] is the one
//! deterministic entry point that repairs all of it, to a **fixed point**, and
//! validates the stable result before returning it. A successful call never
//! returns an invalid creature.
//!
//! ```mermaid
//! flowchart TD
//!     I["creature, straight after<br/>the caller's deletion"] --> R["repair: an IF short a role<br/>→ IDENTITY, roles stripped"]
//!     R --> D["remove dead structure:<br/>non-output nodes with<br/>no outward edge"]
//!     D --> C["constant support invariants:<br/>bias 1, at most three,<br/>none unreferenced"]
//!     C --> F["fold: hidden with no inward edge<br/>→ bias-1 support constant,<br/>squash(bias) into its weights"]
//!     F --> N["canonicalise: constants, hiddens,<br/>outputs; edges sorted by (from, to, role)"]
//!     N --> Q{"anything change?"}
//!     Q -- yes --> R
//!     Q -- no --> M["prune the memetic record<br/>of references the edits stranded"]
//!     M --> V["creature_validate"]
//!     V -- fails --> E["Err(CleanupError::Invalid)"]
//!     V -- passes --> O["Ok(CleanupOutcome)"]
//! ```
//!
//! # Every rewrite is exact
//!
//! Cleanup only ever removes structure nothing reads, or rewrites structure
//! into a form that computes the **same number on every record** (in real
//! arithmetic; the constant rescale can move one `f32` term by an ulp, see
//! below). It never approximates: statistical compensation is the caller's,
//! supplied with the caller's own statistics (Issue #590). Two rewrites carry
//! that weight:
//!
//! - **the constant fold.** A hidden neuron with no inward edge sums nothing,
//!   so its activation is `squash(bias)` on every record — a constant. Its
//!   value is folded into the **weights** of its outward edges and the neuron
//!   becomes (or is replaced by) a bias-`1` support constant, so `w · v`
//!   reaches each target exactly as it did before. In `f32` the move can shift
//!   a term by one ulp, so a neuron whose value reaches a decision (below)
//!   becomes a constant kept at its own value instead, edges unchanged, unless
//!   every moved term is bit-identical (Issue #826).
//! - **the constant rescale.** A constant of value `b` feeding an edge of
//!   weight `w` is the same term as a bias-`1` constant feeding an edge of
//!   weight `w · b`, which is how the "every constant has bias 1" invariant is
//!   reached. The rescale is exact in real arithmetic, and can move a term by
//!   one ulp in `f32`: the forward pass computes `f32(b) · f32(w)`, while the
//!   rescaled edge computes `1 · f32(w · b)`, whose f64 product rounds once to
//!   `f32`. An `IF` whose selector cancels exactly would then take the other
//!   arm, and a discontinuous-squash neuron would flip the same way, so cleanup
//!   itself keeps the original bias of a constant whose value reaches an `IF`
//!   condition or a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`,
//!   `Exponential`, `LogSigmoid` or `TAN`; `SquashType::is_discontinuous`;
//!   `reaches_decision`, Issues #819 and #820) when any rescaled term would not be
//!   bit-identical in `f32`; the
//!   zero-inward fold and the sum merge below follow the same rule (Issue #826). The
//!   caller's exactness probe
//!   (`exact_behaviour_preserved`, used by `compact_creature`, Issue #814) stays
//!   as defence in depth.
//!
//! Both can leave two edges from the same constant into the same target, and
//! merging those is only exact where the target's squash **sums** its inward
//! terms (every point-wise squash, and an `IF` within one role). A
//! `MINIMUM` / `MAXIMUM` target instead takes the smaller / larger of the two
//! constant terms, which is exact because a constant contributes the same term
//! on every record. A sum merge into a target whose value reaches a decision,
//! or into an `IF` condition, is made only when the two edges are that sum's
//! only terms and the target's bias-seeded `f32` sum is bit-identical either
//! way (Issue #826); otherwise cleanup keeps the constants apart instead, and
//! never trades correctness for the constant budget.
//!
//! # Constants are support nodes
//!
//! Constants exist to carry a fixed value into the legal synapse roles, not to
//! be optimised. The invariants this module enforces (Ockham #180) are:
//! every constant has bias exactly [`SUPPORT_CONSTANT_BIAS`] (except one kept
//! for the decision-reaching reason above, Issues #819, #820 and #826), a fold **reuses**
//! an existing compatible constant rather than proliferating new ones, a
//! constant no edge references is removed, and a creature carries at most
//! [`MAX_SUPPORT_CONSTANTS`] of them.
//!
//! That is a deliberate, documented divergence from the TypeScript captures in
//! [`crate::prune_fixtures`], which record constants carrying the folded value
//! in their **bias** (`LOGISTIC(0.4)` and friends). The two forms are the same
//! function of the inputs — `neat-core/tests/prune_cleanup.rs` proves it by
//! activating both — and only this one holds the support-node invariants.
//!
//! # Two boundaries worth naming
//!
//! **Dead structure is "nothing reads it", not "no output reads it".** A node
//! with no outward edge cannot reach an output, and in a `forwardOnly` creature
//! — every creature this fleet trains — those two statements are the same, so
//! the sweep is complete. A *recurrent* creature can hold an island that feeds
//! only itself; each member has an outward edge, so cleanup leaves it alone
//! rather than widening the rule the caller asked for.
//!
//! **The `IF` repair follows the structural gate, not rule 12's exemption.**
//! [`creature_validate`] skips rule 12 for a neuron at index `<= 2`, but
//! [`validate_creature_topology`]'s structural leg has no such exemption and
//! cleanup is gated on both, so an `IF` short a role is repaired wherever it
//! sits.
//!
//! # Two `IF` repair policies, and why there are two
//!
//! [`cleanup_creature`] keeps TypeScript parity ([`IfRepair::Downgrade`]): an
//! `IF` short a role becomes the `IDENTITY` sum of everything still reaching
//! it. That is the one **inexact** rewrite in this module, and it is what the
//! [`crate::prune_fixtures`] captures record.
//!
//! [`cleanup_creature_with`] lets a caller ask for [`IfRepair::Rewrite`]
//! instead (Issue #591): the `IF` is rewritten into the closest form that
//! computes the **same number on every record** — the branch a statically
//! decided condition always takes, or a zero-weight support edge giving back
//! the branch role the removal emptied. **Both** pruning entry points ask for
//! it — synapse pruning from the start (Issue #591), neuron pruning since
//! Ockham #198 — so typed structure is rewritten rather than flattened,
//! whichever way the caller asked for the removal. The parity default is what
//! the [`crate::prune_fixtures`] captures are graded against, and
//! `neat-core/tests/prune_cleanup.rs` is the caller that reproduces them.
//!
//! # What is preserved
//!
//! Observation (input) neurons and output neurons are never removed, never
//! rewritten and never reordered: the declared `input` / `output` widths are
//! the fleet's contract (Issue #550) and the output block's order *is* the
//! output vector. Only hidden and constant neurons are cleanup's to move.

use std::collections::{HashMap, HashSet};

use crate::compact_constant_fold::{
    is_forward_edge, is_read_late, listing_positions, reaches_decision,
};
use crate::creature::{
    CreatureError, CreatureExport, NeuronExport, SynapseExport, canonical_input_index,
    input_wire_uuid, parse_squash_name, parse_synapse_type, squash_name_from,
    synapse_type_name_from, validate_creature_width,
};
use crate::creature_validate::{ValidateOptions, ValidationFailure, creature_validate};
use crate::if_graft::{GraftError, sort_synapses_canonically, validate_creature_topology};
use crate::range::apply_limit_range;
use crate::squash::{SquashType, apply_squash};
use crate::synapse_type::SynapseType;
use crate::topology_invariants::{IfRoles, if_neuron_fault};

/// Bias every surviving constant carries, except a constant kept at its own
/// bias because its value reaches an `IF` condition or a discontinuous-squash
/// neuron (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or
/// `TAN`; `SquashType::is_discontinuous`) and its rescale would round a term (Issues #819 and #820).
///
/// A constant is a support node: it delivers `1`, and the value each consumer
/// wants lives in the **weight** of the edge that reads it, which is what
/// training adjusts. Matches [`crate::if_graft::GRAFT_CONSTANT_BIAS`], so a
/// grafted constant and a folded one are the same kind of node.
pub const SUPPORT_CONSTANT_BIAS: f64 = 1.0;

/// Name prefix of a support constant this module has to mint itself.
///
/// Only [`IfRepair::Rewrite`] ever needs one, and only for a creature that
/// carries no constant at all to hang a restored `IF` role on.
const SUPPORT_CONSTANT_PREFIX: &str = "prune-support-";

/// The most constants a canonical creature carries.
///
/// Three is the number of legal synapse roles a constant may need to support
/// at once (`condition`, `positive`, `negative`); beyond that a constant is
/// duplication, and cleanup merges the surplus into an existing one.
pub const MAX_SUPPORT_CONSTANTS: usize = 3;

/// The full identity of one synapse: the ordered pair **and** the role.
///
/// A pair may repeat into an `IF` target, once per role (Issue #577), so the
/// role is part of what names an edge rather than decoration on it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SynapseKey {
    /// Wire UUID of the source neuron.
    pub from_uuid: String,
    /// Wire UUID of the target neuron.
    pub to_uuid: String,
    /// Role the edge plays at its target.
    pub role: SynapseType,
}

/// What [`cleanup_creature`] produced, and everything it did to get there.
///
/// The record is what a prune operation reports to its own caller: which
/// structure the requested deletion cost beyond the deletion itself.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanupOutcome {
    /// The canonical, validated creature.
    pub creature: CreatureExport,
    /// True when the creature that came back differs from the one supplied.
    pub changed: bool,
    /// How many fixed-point passes were needed; the last one changed nothing.
    pub passes: usize,
    /// Neurons removed as dead structure, in removal order.
    pub removed_neurons: Vec<String>,
    /// Synapses removed alongside them, in removal order.
    pub removed_synapses: Vec<SynapseKey>,
    /// Hidden neurons folded into constant support, in fold order. A neuron
    /// whose fold would move a term that reaches a decision (Issue #826) is
    /// listed too: it becomes a constant kept at its own value rather than a
    /// bias-1 support constant.
    pub folded_neurons: Vec<String>,
    /// Constants whose value moved into their outward weights. A constant kept
    /// at its own bias because its rescale would round a term of a value that
    /// reaches an `IF` condition or a discontinuous-squash neuron (`STEP`,
    /// `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`;
    /// `SquashType::is_discontinuous`; Issues #819 and #820) is not listed.
    pub rescaled_constants: Vec<String>,
    /// Surplus constants merged into a surviving support constant.
    pub merged_constants: Vec<String>,
    /// Constants still over [`MAX_SUPPORT_CONSTANTS`] because no merge of them
    /// would have been exact, named rather than left for a caller to discover.
    ///
    /// Empty in the canonical case. It fills where a surplus constant lands on a
    /// target where one edge cannot carry what two did — cleanup keeps the
    /// constants apart rather than change what the creature computes, and says
    /// so here. It also fills when a constant kept at its own bias (Issue #819)
    /// cannot be merged at scale one.
    pub surplus_constants: Vec<String>,
    /// `IF` neurons downgraded to `IDENTITY` because a required role was gone.
    ///
    /// Only [`IfRepair::Downgrade`] fills this — the one inexact rewrite this
    /// module has, and no pruning entry point asks for it. Under
    /// [`IfRepair::Rewrite`] it is always empty, and
    /// [`Self::static_if_neurons`] / [`Self::restored_if_roles`] carry the
    /// exact rewrites that replaced it.
    pub downgraded_if_neurons: Vec<String>,
    /// `IF` neurons flattened to `IDENTITY` because their condition was
    /// decided: by the creature alone (Issue #591), or by the caller's proof
    /// over its corpus through [`crate::flatten_corpus_decided_ifs`]
    /// (Issue #898).
    pub static_if_neurons: Vec<StaticIfRewrite>,
    /// Zero-weight support edges added to give an `IF` back a branch role it
    /// lost, without changing what it computes (Issue #591).
    pub restored_if_roles: Vec<SynapseKey>,
    /// Hidden `IDENTITY` neurons spliced out, in removal order — creature
    /// neuron order within a pass, passes in sequence (Issue #688).
    ///
    /// Filled only when [`CleanupOptions::splice_identity`] is set. The edges
    /// that named a spliced neuron are **replaced** by the rewired ones rather
    /// than removed, so they are not listed on [`Self::removed_synapses`]; the
    /// creature that comes back is the record of what they became.
    pub spliced_neurons: Vec<String>,
}

/// One `IF` whose condition is decided — by the creature itself, or by the
/// caller's proof over its corpus ([`crate::flatten_corpus_decided_ifs`],
/// Issue #898) — and the branch that therefore survives.
///
/// The other branch cannot be reached on any record, so it is removed and its
/// feeders go with it through the ordinary dead-structure cascade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticIfRewrite {
    /// Wire UUID of the `IF` neuron.
    pub uuid: String,
    /// The branch the condition always takes: [`SynapseType::Positive`] when
    /// the condition sum is `> 0`, [`SynapseType::Negative`] otherwise.
    pub branch: SynapseType,
}

/// How cleanup repairs an `IF` neuron a removal left short of a role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfRepair {
    /// TypeScript parity (`RepairInvalidIfNeurons.ts`): the `IF` becomes the
    /// `IDENTITY` sum of **everything** still reaching it and its inward roles
    /// are stripped. Cheap, total, and not what the `IF` computed — the one
    /// inexact rewrite in this module, reported on
    /// [`CleanupOutcome::downgraded_if_neurons`].
    ///
    /// No pruning entry point asks for it: it is the default so that a caller
    /// grading against the [`crate::prune_fixtures`] captures gets what
    /// TypeScript produced.
    #[default]
    Downgrade,
    /// Issue #591: rewrite the `IF` into the closest form that computes the
    /// **same number on every record**, and never blanket-downgrade.
    ///
    /// | What the removal left | Rewrite | Why it is exact |
    /// |---|---|---|
    /// | a condition the creature decides (no condition edge, or every condition source structurally constant) | `IDENTITY` over the branch that is always taken; the other branch and the condition edges go | the forward pass could never take the other branch |
    /// | a missing `positive` / `negative` branch, condition still varying | a **zero-weight** edge from a support constant into that role | an empty branch sum is `0`, and so is `0 · 1` |
    Rewrite,
}

/// What one cleanup run is allowed to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CleanupOptions {
    /// How an `IF` short a role is repaired.
    pub if_repair: IfRepair,
    /// Splice out every hidden `IDENTITY` neuron that can go exactly
    /// (Issue #688).
    ///
    /// **Off by default**, so [`cleanup_creature`]'s parity answer — the one
    /// the [`crate::prune_fixtures`] captures are graded against — is byte for
    /// byte what it always was. Both pruning entry points switch it on: an
    /// `IDENTITY` neuron forwards `bias + Σ w·a` and nothing else, so the score
    /// charges a whole hidden neuron for a pass-through the creature does not
    /// need.
    pub splice_identity: bool,
}

/// The most net new synapses one splice may add before it stops being worth
/// making.
///
/// `Score.ts`'s `calculateScore` charges each hidden neuron `growthCost` and
/// each synapse `growthCost / 10`, so retiring one neuron pays for up to
/// **nine** net new synapses and the complexity penalty still falls. At ten the
/// trade is a loss, so the splice is refused and the neuron kept — the rule is
/// a ceiling on what a splice may spend, never a reason to leave a cheaper one
/// unmade.
pub const MAX_NET_NEW_SYNAPSES_PER_SPLICE: usize = 9;

/// Why a cleanup produced no creature.
///
/// Every variant means **nothing was returned** — cleanup fails closed rather
/// than handing back a creature it could not make valid.
#[derive(Debug)]
pub enum CleanupError {
    /// The creature broke a [`crate::creature`] rule, e.g. the observation
    /// width contract or an unknown squash name.
    Creature(CreatureError),
    /// A synapse named a neuron the creature does not carry.
    UnknownEndpoint {
        /// The unknown UUID.
        uuid: String,
    },
    /// Two neurons share a wire UUID, so no edge can name either of them.
    DuplicateUuid {
        /// The repeated UUID.
        uuid: String,
    },
    /// A neuron declared a type outside `hidden | output | constant`.
    UnknownNeuronType {
        /// UUID of the offending neuron.
        uuid: String,
        /// The type it declared.
        declared: String,
    },
    /// A synapse pointed at an observation (input) neuron, which takes none.
    SynapseTargetsInput {
        /// UUID of the input neuron.
        uuid: String,
    },
    /// A synapse pointed at a constant, which is a source and never a sink.
    ConstantHasInward {
        /// UUID of the constant.
        uuid: String,
    },
    /// A bias was `NaN` or infinite, so no fold of it could be exact.
    NonFiniteBias {
        /// UUID of the neuron carrying it.
        uuid: String,
    },
    /// A weight was `NaN` or infinite, or a fold or merge made one so (a sum
    /// past `f64::MAX`).
    NonFiniteWeight {
        /// Source neuron UUID.
        from_uuid: String,
        /// Target neuron UUID.
        to_uuid: String,
        /// The offending weight.
        weight: f64,
    },
    /// Two edges would have to merge into one at a target whose squash reads
    /// its inward **count** or squares each term, where merging would change
    /// the value the target computes.
    InexactMerge {
        /// Source neuron UUID.
        from_uuid: String,
        /// Target neuron UUID.
        to_uuid: String,
        /// The target's squash, which is what makes the merge inexact.
        squash: &'static str,
    },
    /// The passes never stopped changing the creature — a defect in this
    /// module, reported rather than looped on.
    NotStable {
        /// How many passes ran before the cap was hit.
        passes: usize,
    },
    /// The stable creature failed the shared validator, so it was not returned.
    Invalid(ValidationFailure),
    /// The stable creature failed the shared topology gate — the index-space
    /// and order-independent legs `creature_validate` does not cover — so it
    /// was not returned.
    MalformedResult(GraftError),
    /// The cleaned creature would break the frozen-topology contract
    /// (Issue #964) against the input, with the tags' frozen marks applied to
    /// both. A frozen neuron or synapse is never rewritten away, so no creature
    /// was returned. [`crate::compact_creature()`] does not surface this: it
    /// narrows the rewrite instead.
    FrozenTopology(crate::frozen_topology::FrozenTopologyError),
}

impl std::fmt::Display for CleanupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CleanupError::Creature(e) => write!(f, "Creature error: {e}"),
            CleanupError::UnknownEndpoint { uuid } => {
                write!(f, "Synapse names unknown neuron {uuid}")
            }
            CleanupError::DuplicateUuid { uuid } => write!(f, "Repeated neuron UUID {uuid}"),
            CleanupError::UnknownNeuronType { uuid, declared } => {
                write!(f, "Neuron {uuid} declares unknown type '{declared}'")
            }
            CleanupError::SynapseTargetsInput { uuid } => {
                write!(f, "Synapse targets input neuron {uuid}")
            }
            CleanupError::ConstantHasInward { uuid } => {
                write!(f, "Constant {uuid} has an inward synapse")
            }
            CleanupError::NonFiniteBias { uuid } => write!(f, "Non-finite bias on neuron {uuid}"),
            CleanupError::NonFiniteWeight {
                from_uuid,
                to_uuid,
                weight,
            } => write!(
                f,
                "Non-finite weight {weight} from {from_uuid} to {to_uuid}"
            ),
            CleanupError::InexactMerge {
                from_uuid,
                to_uuid,
                squash,
            } => write!(
                f,
                "Merging the edges from {from_uuid} into {to_uuid} would change what its {squash} squash computes"
            ),
            CleanupError::NotStable { passes } => {
                write!(f, "Cleanup did not reach a fixed point in {passes} passes")
            }
            CleanupError::Invalid(failure) => write!(
                f,
                "Cleaned creature is invalid ({}): {}",
                failure.reason, failure.message
            ),
            CleanupError::MalformedResult(e) => {
                write!(f, "Cleaned creature failed the topology gate: {e}")
            }
            CleanupError::FrozenTopology(e) => {
                write!(f, "Cleanup would break the frozen topology: {e}")
            }
        }
    }
}

impl std::error::Error for CleanupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CleanupError::Creature(e) => Some(e),
            CleanupError::Invalid(e) => Some(e),
            CleanupError::MalformedResult(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CreatureError> for CleanupError {
    fn from(e: CreatureError) -> Self {
        CleanupError::Creature(e)
    }
}

/// Repair a creature to a canonical fixed point and validate it.
///
/// The single cleanup entry point every prune operation reuses. The input is
/// the creature **as the caller left it** — one neuron or one synapse short,
/// and very possibly invalid because of it. What comes back is canonical,
/// exactly equivalent on every record to what the caller cut, and accepted by
/// [`creature_validate`].
///
/// Cleanup is deterministic (the same input gives the same output, byte for
/// byte) and idempotent: running it on its own result reports
/// [`CleanupOutcome::changed`] `== false` and returns the same creature.
///
/// # Errors
///
/// Returns a [`CleanupError`] when the creature names structure that does not
/// exist, carries a value that is not finite, would need an inexact merge to
/// canonicalise, or is invalid in a way cleanup cannot exactly repair — a
/// backward edge in a `forwardOnly` creature, say. No creature is returned in
/// any of those cases. A cleanup that would remove or rewrite frozen structure
/// is refused as [`CleanupError::FrozenTopology`] (Issue #964).
///
/// # Examples
///
/// ```
/// use neat_core::{cleanup_creature, parse_creature_json};
///
/// // `h-1` fed only `h-2`, and the caller has just removed that edge.
/// let creature = parse_creature_json(r#"{
///   "input":1,"output":1,"forwardOnly":true,
///   "neurons":[
///     {"type":"hidden","uuid":"h-1","bias":0.1,"squash":"LOGISTIC"},
///     {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
///   ],
///   "synapses":[
///     {"weight":1.0,"fromUUID":"input-0","toUUID":"h-1"},
///     {"weight":1.0,"fromUUID":"input-0","toUUID":"output-0"}
///   ]
/// }"#).unwrap();
///
/// let outcome = cleanup_creature(&creature).unwrap();
/// assert!(outcome.changed);
/// assert_eq!(outcome.removed_neurons, vec!["h-1".to_string()]);
/// assert_eq!(outcome.creature.neurons.len(), 1);
/// ```
pub fn cleanup_creature(creature: &CreatureExport) -> Result<CleanupOutcome, CleanupError> {
    cleanup_creature_with(creature, CleanupOptions::default())
}

/// [`cleanup_creature`], with the caller's choice of `IF` repair policy.
///
/// The default policy is TypeScript parity ([`IfRepair::Downgrade`]); synapse
/// pruning (Issue #591) asks for [`IfRepair::Rewrite`] instead, so an `IF` that
/// lost a role is rewritten into a form that computes the same number rather
/// than flattened into a sum it never took.
///
/// # Errors
///
/// The same [`CleanupError`]s as [`cleanup_creature`], including
/// [`CleanupError::FrozenTopology`] when the cleanup would break the frozen
/// rule (Issue #964).
///
/// # Examples
///
/// ```
/// use neat_core::{CleanupOptions, IfRepair, SynapseType, cleanup_creature_with, parse_creature_json};
///
/// // `if-1` lost its only condition source, so the condition sum is 0 on every
/// // record and the negative branch is the only one the forward pass takes.
/// let creature = parse_creature_json(r#"{
///   "input":1,"output":1,"forwardOnly":true,
///   "neurons":[
///     {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
///     {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
///     {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
///   ],
///   "synapses":[
///     {"weight":1.0,"fromUUID":"input-0","toUUID":"h-a"},
///     {"weight":2.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
///     {"weight":-3.0,"fromUUID":"h-a","toUUID":"if-1","type":"negative"},
///     {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
///   ]
/// }"#).unwrap();
///
/// let options = CleanupOptions { if_repair: IfRepair::Rewrite, splice_identity: false };
/// let outcome = cleanup_creature_with(&creature, options).unwrap();
///
/// assert_eq!(outcome.static_if_neurons[0].uuid, "if-1");
/// assert_eq!(outcome.static_if_neurons[0].branch, SynapseType::Negative);
/// // Only the negative arm survives, at its own weight.
/// assert_eq!(outcome.creature.synapses[1].weight, -3.0);
/// ```
///
/// With [`CleanupOptions::splice_identity`] as well — what both pruning entry
/// points ask for — the two `IDENTITY` relays the rewrite leaves behind go too,
/// and the observation reaches the output on one edge of `1 · -3` (Issue #688):
///
/// ```
/// # use neat_core::{CleanupOptions, IfRepair, cleanup_creature_with, parse_creature_json};
/// # let creature = parse_creature_json(r#"{
/// #   "input":1,"output":1,"forwardOnly":true,
/// #   "neurons":[
/// #     {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
/// #     {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
/// #     {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
/// #   ],
/// #   "synapses":[
/// #     {"weight":1.0,"fromUUID":"input-0","toUUID":"h-a"},
/// #     {"weight":2.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
/// #     {"weight":-3.0,"fromUUID":"h-a","toUUID":"if-1","type":"negative"},
/// #     {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
/// #   ]
/// # }"#).unwrap();
/// let options = CleanupOptions { if_repair: IfRepair::Rewrite, splice_identity: true };
/// let outcome = cleanup_creature_with(&creature, options).unwrap();
///
/// assert_eq!(outcome.spliced_neurons, vec!["h-a".to_string(), "if-1".to_string()]);
/// assert_eq!(outcome.creature.neurons.len(), 1);
/// assert_eq!(outcome.creature.synapses[0].weight, -3.0);
/// ```
pub fn cleanup_creature_with(
    creature: &CreatureExport,
    options: CleanupOptions,
) -> Result<CleanupOutcome, CleanupError> {
    let outcome = cleanup_creature_with_unchecked(creature, options)?;
    admit_frozen(creature, None, &outcome.creature)?;
    Ok(outcome)
}

/// [`cleanup_creature_with`] without the frozen-topology check (Issue #964),
/// for `prune_neuron` and `prune_synapse`: each checks its own whole result
/// with `check_frozen_result`, so a cascade that would remove frozen structure
/// answers with the prune's own `PruneError::FrozenTopology` rather than a
/// wrapped `PruneError::Cleanup`.
pub(crate) fn cleanup_creature_with_unchecked(
    creature: &CreatureExport,
    options: CleanupOptions,
) -> Result<CleanupOutcome, CleanupError> {
    cleanup_creature_impl(creature, options, None)
}

/// Canonical cleanup with transactional tag preservation through its rewrites.
/// A refused cleanup leaves the caller's tags unchanged.
///
/// # Errors
///
/// The same [`CleanupError`]s as [`cleanup_creature_with`]. The frozen rule
/// (Issue #964) reads the struct marks and the `tags`' frozen sets alike, and
/// a violation is [`CleanupError::FrozenTopology`] with the tags unchanged.
pub fn cleanup_creature_with_tags(
    creature: &CreatureExport,
    options: CleanupOptions,
    tags: &mut crate::compact_tags::CompactionTags,
) -> Result<CleanupOutcome, CleanupError> {
    // The frozen sets are read as they were before the cleanup, which prunes
    // them to the surviving structure; nothing frozen costs no clone.
    let frozen = !tags.frozen_neurons.is_empty()
        || !tags.frozen_synapses.is_empty()
        || crate::frozen_topology::has_frozen(creature);
    let before = frozen.then(|| tags.clone());
    let outcome = cleanup_creature_impl(creature, options, Some(tags))?;
    if let Some(before) = before
        && let Err(e) = admit_frozen(creature, Some(&before), &outcome.creature)
    {
        *tags = before;
        return Err(e);
    }
    Ok(outcome)
}

/// [`cleanup_creature_with_tags`] without the frozen-topology check
/// (Issue #964), for compaction: it admits each rewrite through
/// `frozen_gated`, which narrows a rewrite that would break the rule instead
/// of refusing it, and so needs the unchecked result to narrow.
pub(crate) fn cleanup_creature_with_tags_unchecked(
    creature: &CreatureExport,
    options: CleanupOptions,
    tags: &mut crate::compact_tags::CompactionTags,
) -> Result<CleanupOutcome, CleanupError> {
    cleanup_creature_impl(creature, options, Some(tags))
}

/// Move the working record through cleanup when no frozen rewrite can need it back.
/// The second result reports changes to the record independently of topology order.
pub(crate) fn cleanup_creature_moving_memetic(
    creature: &mut CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> Result<(CleanupOutcome, bool), CleanupError> {
    let record = creature.memetic.take();
    let before = memetic_reference_count(&record);
    // Preserve PartialEq's treatment of NaNs in a native caller's record.
    let reflexive = PartialEq::eq(&record, &record);
    let mut outcome =
        cleanup_creature_impl_with_record(creature, CleanupOptions::default(), Some(tags), || {
            record
        })?;
    let record = outcome.creature.memetic.take();
    let record_changed = !reflexive || before != memetic_reference_count(&record);
    outcome.changed = record_changed || outcome.creature != *creature;
    outcome.creature.memetic = record;
    Ok((outcome, record_changed))
}

fn memetic_reference_count(record: &Option<crate::creature::MemeticExport>) -> usize {
    record.as_ref().map_or(0, |record| {
        record.biases.len()
            + match &record.weights {
                crate::creature::MemeticWeights::Rows(rows) => rows.len(),
                crate::creature::MemeticWeights::ById(by_id) => {
                    by_id.len() + by_id.values().map(Vec::len).sum::<usize>()
                }
            }
    })
}

/// Refuse `result` when it breaks the frozen-topology rule against `input`,
/// both read with `tags`' frozen marks applied (Issue #964). Nothing frozen
/// means nothing to clone.
pub(crate) fn admit_frozen(
    input: &CreatureExport,
    tags: Option<&crate::compact_tags::CompactionTags>,
    result: &CreatureExport,
) -> Result<(), CleanupError> {
    let tagged = tags.filter(|t| !t.frozen_neurons.is_empty() || !t.frozen_synapses.is_empty());
    if tagged.is_none() && !crate::frozen_topology::has_frozen(input) {
        return Ok(());
    }
    let mut reference = input.clone_structure();
    let mut after = result.clone_structure();
    if let Some(tags) = tagged {
        tags.apply_frozen_marks(&mut reference);
        tags.apply_frozen_marks(&mut after);
    }
    crate::frozen_topology::check_frozen_topology(&reference, &after)
        .map_err(CleanupError::FrozenTopology)
}

fn cleanup_creature_impl(
    creature: &CreatureExport,
    options: CleanupOptions,
    tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> Result<CleanupOutcome, CleanupError> {
    cleanup_creature_impl_with_record(creature, options, tags, || creature.memetic.clone())
}

fn cleanup_creature_impl_with_record(
    creature: &CreatureExport,
    options: CleanupOptions,
    tags: Option<&mut crate::compact_tags::CompactionTags>,
    record: impl FnOnce() -> Option<crate::creature::MemeticExport>,
) -> Result<CleanupOutcome, CleanupError> {
    validate_creature_width(creature)?;

    check_references(creature)?;
    let mut engine = Engine::new(creature.clone_structure(), options);
    engine.tags = tags.as_deref().cloned();

    let cap = 8 + 4 * (creature.neurons.len() + creature.synapses.len());
    let mut passes = 0usize;
    loop {
        if passes >= cap {
            return Err(CleanupError::NotStable { passes });
        }
        passes += 1;

        let mut changed = engine.repair_if_neurons()?;
        changed |= engine.remove_dead_structure()?;
        // Constants are normalised before the fold so a fold has bias-1
        // support nodes to reuse rather than minting one of its own.
        changed |= engine.normalise_constants()?;
        changed |= engine.fold_zero_inward_hidden()?;
        changed |= engine.canonicalise()?;
        // Last, so the splice reads canonical edges — one row per readable key,
        // roles stripped where the target cannot tell them apart. A splice that
        // fires re-enters the loop, where the `IF` rewrite gets its chance at a
        // condition the splice has just made decidable.
        changed |= engine.splice_identity_neurons()?;

        if !changed {
            break;
        }
    }

    let mut result = engine.creature;
    // Rule 31's inverse: a memetic entry naming structure the edits removed
    // would make the creature invalid, so the record is pruned of exactly
    // those references (NEAT-AI-Lamarck#197) — never dropped wholesale.
    result.memetic = record();
    result.prune_memetic();
    let changed = result != *creature;

    let options = ValidateOptions {
        neurons: None,
        connections: None,
        feedback_loop: None,
        forward_only: result.forward_only,
    };
    creature_validate(&result, &options).map_err(CleanupError::Invalid)?;
    // Both gates, as `if_graft::validated` does: `creature_validate` speaks the
    // TypeScript rule table, `validate_creature_topology` adds the index-space
    // and order-independent legs (including `validate_no_duplicate_synapses`).
    // A creature this module produced must satisfy both or not be returned.
    validate_creature_topology(&result).map_err(CleanupError::MalformedResult)?;

    let surplus_constants: Vec<String> = result
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .skip(MAX_SUPPORT_CONSTANTS)
        .map(|n| n.uuid.clone())
        .collect();

    if let (Some(destination), Some(mut metadata)) = (tags, engine.tags.take()) {
        metadata.retain_for(&result);
        *destination = metadata;
    }

    Ok(CleanupOutcome {
        creature: result,
        changed,
        passes,
        removed_neurons: engine.removed_neurons,
        removed_synapses: engine.removed_synapses,
        folded_neurons: engine.folded_neurons,
        rescaled_constants: engine.rescaled_constants,
        merged_constants: engine.merged_constants,
        surplus_constants,
        downgraded_if_neurons: engine.downgraded_if_neurons,
        static_if_neurons: engine.static_if_neurons,
        restored_if_roles: engine.restored_if_roles,
        spliced_neurons: engine.spliced_neurons,
    })
}

/// Result of the narrow legacy orphan-cleanup operation.
#[derive(Debug, Clone, PartialEq)]
pub struct OrphanCleanup {
    /// Updated creature; no unrelated compaction is performed.
    pub creature: CreatureExport,
    /// Hidden or constant neurons removed for having no outward connections.
    pub removed: usize,
    /// Hidden neurons converted in place to constants.
    pub converted: usize,
}

/// Remove legacy orphans and convert zero-inward live hidden neurons only.
///
/// Intermediate repair shapes are accepted; no full validation, constant
/// rescaling, IF repair or identity splicing takes place.
///
/// # Errors
/// Returns errors for invalid width or surviving dangling references, and
/// [`CleanupError::FrozenTopology`] when the cleanup would break the
/// frozen-topology rule (Issue #964).
pub fn cleanup_orphaned_neurons(creature: &CreatureExport) -> Result<OrphanCleanup, CleanupError> {
    let cleaned = cleanup_orphaned_neurons_impl(creature)?;
    admit_frozen(creature, None, &cleaned.creature)?;
    Ok(cleaned)
}

fn cleanup_orphaned_neurons_impl(creature: &CreatureExport) -> Result<OrphanCleanup, CleanupError> {
    validate_creature_width(creature)?;
    let mut engine = Engine::new(creature.clone(), CleanupOptions::default());
    let inward: HashSet<&str> = creature
        .synapses
        .iter()
        .map(|s| s.to_uuid.as_str())
        .collect();
    let outward: HashSet<&str> = creature
        .synapses
        .iter()
        .map(|s| s.from_uuid.as_str())
        .collect();
    let mut converted = 0;
    for neuron in &mut engine.creature.neurons {
        if kind_of(neuron)? == Kind::Hidden
            && !inward.contains(neuron.uuid.as_str())
            && outward.contains(neuron.uuid.as_str())
        {
            if !neuron.bias.is_finite() {
                return Err(CleanupError::NonFiniteBias {
                    uuid: neuron.uuid.clone(),
                });
            }
            if neuron.squash.is_some() {
                neuron.bias = crate::compact_orphan_activation::orphan_bias_activation(
                    squash_of(neuron)?,
                    neuron.bias,
                );
            }
            neuron.neuron_type = "constant".to_string();
            neuron.squash = None;
            converted += 1;
        }
    }
    engine.remove_dead_structure()?;
    let removed = engine.removed_neurons.len();
    if removed > 0 {
        engine.creature.memetic = None;
    }
    engine.order_neurons()?;
    check_references_with(&engine.creature, false)?;
    Ok(OrphanCleanup {
        creature: engine.creature,
        removed,
        converted,
    })
}

/// Apply only the selected IDENTITY splice, sharing cleanup's rewrite planner.
///
/// Unlike a full cleanup this does not select other neurons or repair topology.
/// The legacy selected splice has no net-new-edge score-policy cap; ordinary
/// cleanup continues to use `MAX_NET_NEW_SYNAPSES_PER_SPLICE`.
/// The selected edges must all read in the same tick, even when the creature's
/// `forwardOnly` flag is absent. Simplification can therefore handle an acyclic
/// legacy export without changing the meaning of recurrent edges.
pub(crate) fn splice_selected_identity(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<Option<CreatureExport>, CleanupError> {
    validate_creature_width(creature)?;
    check_references(creature)?;
    let Some(index) = creature.neurons.iter().position(|n| n.uuid == uuid) else {
        return Ok(None);
    };
    let neuron = &creature.neurons[index];
    if kind_of(neuron)? != Kind::Hidden || squash_of(neuron)? != SquashType::Identity {
        return Ok(None);
    }
    let index_of = |id: &str| {
        creature
            .neurons
            .iter()
            .position(|n| n.uuid == id)
            .map(|i| creature.input + i)
            .or_else(|| crate::creature::canonical_input_index(id).filter(|i| *i < creature.input))
    };
    let selected_index = creature.input + index;
    if creature.synapses.iter().any(|edge| {
        (edge.to_uuid == uuid && index_of(&edge.from_uuid).is_none_or(|i| i >= selected_index))
            || (edge.from_uuid == uuid
                && index_of(&edge.to_uuid).is_none_or(|i| i <= selected_index))
    }) {
        return Ok(None);
    }
    let mut engine = Engine::new(creature.clone(), CleanupOptions::default());
    let Some(plan) = engine.plan_splice(uuid, None)? else {
        return Ok(None);
    };
    engine.apply_splice(plan);
    engine.creature.memetic = None;
    engine.sort_synapses()?;
    Ok(Some(engine.creature))
}

/// What a neuron is, once its declared type has been checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Constant,
    Hidden,
    Output,
}

/// How two edges from the same source into the same target combine, if at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeRule {
    /// The target sums its inward terms, so one edge of the summed weight says
    /// the same thing. Every point-wise squash, and an `IF` within one role.
    Sum,
    /// `MINIMUM` takes the smallest term. Two terms from the same constant of
    /// bias `b` are `b · w`, which is monotone in `w`: for `b >= 0` the smaller
    /// weight carries the smaller term, for `b < 0` the larger weight does.
    MinWeight,
    /// `MAXIMUM`, by the same argument as [`MergeRule::MinWeight`] with the
    /// two orderings swapped.
    MaxWeight,
}

fn merge_rule(squash: SquashType) -> MergeRule {
    match squash {
        SquashType::Minimum => MergeRule::MinWeight,
        SquashType::Maximum => MergeRule::MaxWeight,
        _ => MergeRule::Sum,
    }
}

/// Does this target **sum** its inward terms?
///
/// Asked through [`merge_rule`] — cleanup's existing answer to "can two rows
/// into this target become one by adding their weights" — rather than a second
/// exhaustive `match` over [`SquashType`] (Issue #673). [`MergeRule::Sum`] is
/// every point-wise squash plus an `IF` within one role, which is exactly the
/// set a spliced neuron's terms can be distributed into.
fn sums_inward_terms(squash: SquashType) -> bool {
    merge_rule(squash) == MergeRule::Sum
}

fn kind_of(neuron: &NeuronExport) -> Result<Kind, CleanupError> {
    match neuron.neuron_type.as_str() {
        "constant" => Ok(Kind::Constant),
        "hidden" => Ok(Kind::Hidden),
        "output" => Ok(Kind::Output),
        other => Err(CleanupError::UnknownNeuronType {
            uuid: neuron.uuid.clone(),
            declared: other.to_string(),
        }),
    }
}

/// The squash a neuron activates with. A constant emits its bias whatever it
/// declares, so it reads as `IDENTITY` here (and cleanup strips the field).
pub(crate) fn squash_of(neuron: &NeuronExport) -> Result<SquashType, CleanupError> {
    if neuron.neuron_type == "constant" {
        return Ok(SquashType::Identity);
    }
    Ok(parse_squash_name(
        neuron.squash.as_deref().unwrap_or("IDENTITY"),
    )?)
}

/// The role an edge plays where its target can tell roles apart.
///
/// Only an `IF` keeps a sum per role; every other squash sums whatever reaches
/// it, so two roles into one of those are the same edge written twice.
///
/// At an `IF`, [`SynapseType::Standard`] **is** the positive role: an untyped
/// inward edge lands in the positive accumulator in
/// [`crate::network::CompiledNetwork::activate`] and tallies as positive in
/// [`IfRoles::tally`], so the two spellings name one branch and are folded to
/// one answer here. Reading them apart is what would let a request for the
/// positive arm miss an untyped row, which is the refusal Issue #591 exists to
/// remove.
///
/// Crate-visible because [`crate::prune_synapse`] resolves the *requested*
/// role through it (Issue #591): one definition of "what names an edge", so a
/// request and a canonicalisation can never disagree.
pub(crate) fn canonical_role(target_squash: SquashType, role: SynapseType) -> SynapseType {
    if target_squash != SquashType::If {
        return SynapseType::Standard;
    }
    match role {
        SynapseType::Standard => SynapseType::Positive,
        other => other,
    }
}

fn role_of(synapse: &SynapseExport) -> SynapseType {
    parse_synapse_type(synapse.synapse_type.as_deref())
}

/// The working state of one cleanup run.
struct Engine {
    creature: CreatureExport,
    tags: Option<crate::compact_tags::CompactionTags>,
    options: CleanupOptions,
    removed_neurons: Vec<String>,
    removed_synapses: Vec<SynapseKey>,
    folded_neurons: Vec<String>,
    rescaled_constants: Vec<String>,
    merged_constants: Vec<String>,
    downgraded_if_neurons: Vec<String>,
    static_if_neurons: Vec<StaticIfRewrite>,
    restored_if_roles: Vec<SynapseKey>,
    spliced_neurons: Vec<String>,
}

/// One hidden `IDENTITY` neuron's splice, worked out in full before any of it
/// is applied.
///
/// Every refusal — an inexact merge, a non-finite product, too many net new
/// synapses — is found while the plan is being built, so the creature is never
/// left half-rewired by a splice that turns out not to qualify.
struct SplicePlan {
    /// Metadata transformed by the same accepted edge plan.
    tags: Option<crate::compact_tags::CompactionTags>,
    /// The neuron that goes.
    uuid: String,
    /// The whole synapse list as it will be: the edges that never named the
    /// neuron, plus the rewired ones, with collisions already merged.
    synapses: Vec<SynapseExport>,
    /// `w_out · bias` per target, for the targets that sum their inward terms.
    bias_deltas: Vec<(String, f64)>,
}

/// What the `IF` repair reads about each `IF`, built in one pass over the
/// creature instead of a scan of every synapse per `IF` (NEAT-AI#4281): the
/// rows of `synapses` that reach each neuron, in storage order, and every
/// neuron's listing index ([`listing_positions`]).
///
/// It describes the creature it was built from, so the repair updates it after
/// any rewrite that could change what a later `IF` reads through it (see
/// [`Engine::rewrite_if_neurons`] and [`InwardIndex::forget`]).
struct InwardIndex {
    /// Row indices into `synapses`, by `to_uuid`, ascending.
    inward: HashMap<String, Vec<usize>>,
    /// [`listing_positions`]: each neuron's index in `neurons`.
    position: HashMap<String, usize>,
}

impl InwardIndex {
    fn of(creature: &CreatureExport) -> Self {
        let mut inward: HashMap<String, Vec<usize>> =
            HashMap::with_capacity(creature.neurons.len());
        for (row, synapse) in creature.synapses.iter().enumerate() {
            match inward.get_mut(&synapse.to_uuid) {
                Some(rows) => rows.push(row),
                None => {
                    inward.insert(synapse.to_uuid.clone(), vec![row]);
                }
            }
        }
        Self {
            inward,
            position: listing_positions(creature),
        }
    }

    /// Forget `dropped` — rows of `synapses` reaching `uuid`, ascending — after
    /// a flatten dropped them ([`Engine::flatten_static_if`]).
    ///
    /// The rows stay in `synapses` until the pass removes them in one sweep,
    /// so no other row moves and only `uuid`'s list changes. `uuid` stops
    /// being a key once nothing reaches it, so a later condition reading it
    /// sees a neuron with no inward edge, as a scan of the creature the
    /// flatten left would.
    ///
    /// # Panics
    ///
    /// When a dropped row is not one of `uuid`'s: the index would no longer
    /// describe the creature, and answering from it would be wrong.
    fn forget(&mut self, uuid: &str, dropped: &[usize]) {
        if dropped.is_empty() {
            return;
        }
        let rows = self
            .inward
            .get_mut(uuid)
            .expect("a flatten dropped rows from an IF the inward index does not list");
        let before = rows.len();
        rows.retain(|row| dropped.binary_search(row).is_err());
        assert_eq!(
            before - rows.len(),
            dropped.len(),
            "a flatten of {uuid} dropped rows the inward index does not give it"
        );
        if rows.is_empty() {
            self.inward.remove(uuid);
        }
    }

    /// The rows of `synapses` reaching `uuid`, in storage order.
    fn rows(&self, uuid: &str) -> &[usize] {
        self.inward.get(uuid).map_or(&[], Vec::as_slice)
    }

    /// The listing index of the neuron `uuid`. Cleanup refuses a duplicate
    /// UUID before any pass ([`check_references`]) and no pass mints one, so
    /// this is the neuron a scan of `neurons` finds first.
    fn listed(&self, uuid: &str) -> usize {
        self.position[uuid]
    }

    /// The roles still reaching one `IF`, and how many edges carry them.
    fn inward_roles(&self, creature: &CreatureExport, uuid: &str) -> (usize, IfRoles) {
        let rows = self.rows(uuid);
        let roles = rows.iter().map(|&row| role_of(&creature.synapses[row]));
        (rows.len(), IfRoles::tally(roles))
    }

    /// [`static_condition_branch`], read through the index.
    fn static_condition_branch(
        &self,
        creature: &CreatureExport,
        uuid: &str,
    ) -> Result<Option<SynapseType>, CleanupError> {
        decide_static_branch(
            &self.position,
            || self.rows(uuid).iter().map(|&row| &creature.synapses[row]),
            |source| {
                fixed_activation_from(
                    creature,
                    source,
                    || self.inward.contains_key(source),
                    || {
                        self.position
                            .get(source)
                            .map(|&listed| &creature.neurons[listed])
                    },
                )
            },
        )
    }
}

impl Engine {
    fn new(creature: CreatureExport, options: CleanupOptions) -> Self {
        Self {
            creature,
            tags: None,
            options,
            removed_neurons: Vec::new(),
            removed_synapses: Vec::new(),
            folded_neurons: Vec::new(),
            rescaled_constants: Vec::new(),
            merged_constants: Vec::new(),
            downgraded_if_neurons: Vec::new(),
            static_if_neurons: Vec::new(),
            restored_if_roles: Vec::new(),
            spliced_neurons: Vec::new(),
        }
    }

    /// Every neuron's squash, by UUID — rebuilt per pass rather than cached,
    /// so it can never describe a creature the passes have already changed.
    fn squash_map(&self) -> Result<HashMap<String, SquashType>, CleanupError> {
        let mut map = HashMap::with_capacity(self.creature.neurons.len());
        for neuron in &self.creature.neurons {
            map.insert(neuron.uuid.clone(), squash_of(neuron)?);
        }
        Ok(map)
    }

    fn squash_of_uuid(&self, uuid: &str) -> Result<SquashType, CleanupError> {
        self.creature
            .neurons
            .iter()
            .find(|n| n.uuid == uuid)
            .ok_or_else(|| CleanupError::UnknownEndpoint {
                uuid: uuid.to_string(),
            })
            .and_then(squash_of)
    }

    /// Is `uuid` a **support** constant — a constant worth exactly 1?
    ///
    /// A constant kept at its own bias because its rescale would round an
    /// `IF`-reaching or discontinuous-squash-reaching term (Issue #819) is **not** one:
    /// it rejects it. The constant cap relies on that, since folding one
    /// constant's edges onto another at scale 1 is only exact between two
    /// bias-1 constants ([`Engine::enforce_constant_cap`]).
    fn is_support_constant(&self, uuid: &str) -> bool {
        self.constant_bias(uuid) == Some(SUPPORT_CONSTANT_BIAS)
    }

    /// The value a constant delivers — its bias — or `None` when `uuid` is not
    /// a constant.
    ///
    /// The `MINIMUM` / `MAXIMUM` merge is exact for a constant of **any** bias
    /// `b`, because both terms are `b · w` (Issue #819), so the merge asks for
    /// the value rather than whether it happens to be 1.
    fn constant_bias(&self, uuid: &str) -> Option<f64> {
        self.creature
            .neurons
            .iter()
            .find(|n| n.uuid == uuid && n.neuron_type == "constant")
            .map(|n| n.bias)
    }

    /// Repair every `IF` neuron a removal left short of a role, under the
    /// caller's [`IfRepair`] policy.
    fn repair_if_neurons(&mut self) -> Result<bool, CleanupError> {
        match self.options.if_repair {
            IfRepair::Downgrade => self.downgrade_if_neurons(),
            IfRepair::Rewrite => self.rewrite_if_neurons(),
        }
    }

    /// Every `IF` neuron in the creature, in list order.
    fn if_uuids(&self) -> Result<Vec<String>, CleanupError> {
        let mut uuids = Vec::new();
        for neuron in &self.creature.neurons {
            if squash_of(neuron)? == SquashType::If {
                uuids.push(neuron.uuid.clone());
            }
        }
        Ok(uuids)
    }

    /// Downgrade every `IF` neuron a removal left short of a role.
    ///
    /// An `IF` needs a `condition`, a positive and a negative branch to mean
    /// anything (validation rule 12); without one it cannot branch, so it
    /// becomes the `IDENTITY` sum of whatever still reaches it and its inward
    /// roles — now unreadable — are stripped. The rows that were only distinct
    /// by role are summed into one by [`Engine::canonicalise`].
    fn downgrade_if_neurons(&mut self) -> Result<bool, CleanupError> {
        let if_uuids = self.if_uuids()?;
        // Built once: the loop only retypes an `IF` and strips the roles of
        // the edges into it, so no neuron or synapse moves and every row the
        // index holds stays where it is (NEAT-AI#4281).
        let index = InwardIndex::of(&self.creature);

        let mut changed = false;
        for uuid in if_uuids {
            // `IfRoles` / `if_neuron_fault` are the single home of "does this
            // IF carry all three roles" (Issue #560) — asked here rather than
            // restated, so a repair and a validation can never disagree.
            let (inward, roles) = index.inward_roles(&self.creature, &uuid);
            if if_neuron_fault(inward, roles).is_none() {
                continue;
            }

            let listed = index.listed(&uuid);
            self.creature.neurons[listed].squash =
                Some(squash_name_from(SquashType::Identity).to_string());
            // Storage order, as a scan of every synapse would visit them.
            for &row in index.rows(&uuid) {
                let synapse = &mut self.creature.synapses[row];
                let original = self.tags.as_ref().map(|_| synapse.clone());
                synapse.synapse_type = None;
                if let (Some(tags), Some(original)) = (self.tags.as_mut(), original.as_ref()) {
                    tags.normalise_synapse_role(original, synapse);
                }
            }
            self.downgraded_if_neurons.push(uuid);
            changed = true;
        }
        Ok(changed)
    }

    /// Rewrite every `IF` neuron into the closest form that computes the same
    /// number on every record (Issue #591).
    ///
    /// Two rewrites, both exact, and neither of them a refusal:
    ///
    /// - **the condition the creature decides.** With no condition edge the
    ///   condition sum is `0`, and `0 > 0` is false, so the forward pass takes
    ///   the negative branch on every record; with every condition source
    ///   structurally fixed the sum is a number this module can compute. Either
    ///   way one branch is unreachable, so the neuron becomes the `IDENTITY`
    ///   sum of the branch that survives and the condition edges and the dead
    ///   branch go — [`Engine::remove_dead_structure`] then takes whatever fed
    ///   only them.
    /// - **the branch that lost its last edge.** An empty branch sum is `0`,
    ///   which is exactly what a zero-weight edge from a support constant
    ///   contributes, so that edge restores validation rule 12 without moving a
    ///   single output.
    fn rewrite_if_neurons(&mut self) -> Result<bool, CleanupError> {
        let if_uuids = self.if_uuids()?;
        // Read once per `IF` instead of a scan of every synapse per `IF`
        // (NEAT-AI#4281). Every read below goes through the index, never
        // through `synapses` directly. A flatten's dropped edges stay in
        // `synapses` until the loop ends and are removed in one sweep, so no
        // row moves while the index is in use and a pass with many decided
        // `IF`s walks the synapses once rather than once per flatten; the
        // index forgets the dropped rows at once ([`InwardIndex::forget`]), so
        // later `IF`s read the creature the flatten left. A restored arm needs
        // no update, because nothing it changes is read again in this pass:
        // - its new edge reaches the `IF` being repaired, and each `IF` is
        //   visited once;
        // - that `IF` is already a key of the index, since a restore only
        //   follows a condition that varies, so it has a condition edge;
        // - its source is a constant: an existing one is already listed and
        //   has no inward edge, and a minted one feeds only this `IF`, so no
        //   later condition reads it.
        let mut index = InwardIndex::of(&self.creature);
        let mut dropped: Vec<usize> = Vec::new();

        let mut changed = false;
        for uuid in if_uuids {
            if let Some(branch) = index.static_condition_branch(&self.creature, &uuid)? {
                dropped.extend(self.flatten_static_if(&mut index, &uuid, branch));
                self.static_if_neurons
                    .push(StaticIfRewrite { uuid, branch });
                changed = true;
                continue;
            }

            // The condition varies, so the `IF` still has to branch: give back
            // whichever arm the removal emptied rather than refuse the removal.
            //
            // `if_neuron_fault` (Issue #560) is the single home of "is this IF
            // wired", and `downgrade_if_neurons` asks it; it reports only the
            // *first* fault, so it cannot say which arms to restore when both
            // are empty. The tally it is built from answers that, and restoring
            // every empty arm satisfies the fault helper by construction.
            let (_, roles) = index.inward_roles(&self.creature, &uuid);
            for role in [SynapseType::Positive, SynapseType::Negative] {
                let present = match role {
                    SynapseType::Negative => roles.negative,
                    _ => roles.positive,
                };
                if present {
                    continue;
                }
                self.restore_if_role(&uuid, role);
                changed = true;
            }
        }
        // Every dropped row predates the restored arms, which were appended.
        dropped.sort_unstable();
        remove_rows(&mut self.creature.synapses, &dropped);
        Ok(changed)
    }

    /// Turn a statically-decided `IF` into the `IDENTITY` sum of the branch it
    /// always takes, dropping the condition edges and the branch it never does.
    ///
    /// The edges that go are recorded and left in place, and `index` forgets
    /// them: [`Engine::rewrite_if_neurons`] removes every flatten's rows in one
    /// sweep once the pass is over, so no flatten moves a row another `IF`
    /// is read through. Answers the rows that went.
    fn flatten_static_if(
        &mut self,
        index: &mut InwardIndex,
        uuid: &str,
        branch: SynapseType,
    ) -> Vec<usize> {
        let listed = index.listed(uuid);
        self.creature.neurons[listed].squash =
            Some(squash_name_from(SquashType::Identity).to_string());
        let removed = flatten_branch_edges(
            &mut self.creature.synapses,
            index.rows(uuid),
            branch,
            self.tags.as_mut(),
        );
        let rows: Vec<usize> = removed.iter().map(|(row, _)| *row).collect();
        index.forget(uuid, &rows);
        self.removed_synapses
            .extend(removed.into_iter().map(|(_, key)| key));
        rows
    }

    /// Give an `IF` back a branch role, as a unit-weight edge from a
    /// zero-valued support constant: the role's term reads `1.0 · 0.0`,
    /// exactly what a missing term contributes, without manufacturing a
    /// zero-weight synapse (Issue #908).
    fn restore_if_role(&mut self, uuid: &str, role: SynapseType) {
        let support = self.any_zero_valued_constant();

        self.creature.synapses.push(SynapseExport {
            from_uuid: support.clone(),
            to_uuid: uuid.to_string(),
            weight: 1.0,
            synapse_type: synapse_type_name_from(role).map(str::to_string),
            frozen: None,
        });
        self.restored_if_roles.push(SynapseKey {
            from_uuid: support,
            to_uuid: uuid.to_string(),
            role,
        });
    }

    /// Give a hidden neuron a unit-weight untyped inward edge from a
    /// zero-valued support constant, so it has an input without its
    /// pre-activation moving (Issue #908: `1.0 · 0.0` instead of a
    /// zero-weight edge; the neuron stays a hidden, so its recurrent
    /// tick-late reads keep their semantics).
    fn feed_with_zero_weight(&mut self, uuid: &str) {
        let support = self.any_zero_valued_constant();
        self.creature.synapses.push(SynapseExport {
            from_uuid: support,
            to_uuid: uuid.to_string(),
            weight: 1.0,
            synapse_type: None,
            frozen: None,
        });
    }

    /// The first constant whose value is exactly zero, else one minted —
    /// the source of unit-weight edges whose terms must read exactly zero
    /// (Issue #908).
    fn any_zero_valued_constant(&mut self) -> String {
        match self
            .creature
            .neurons
            .iter()
            .find(|n| n.neuron_type == "constant" && n.bias == 0.0)
        {
            Some(constant) => constant.uuid.clone(),
            None => self.mint_constant(0.0),
        }
    }

    /// Mint a support constant carrying exactly `bias`.
    fn mint_constant(&mut self, bias: f64) -> String {
        let mut index = 0usize;
        let uuid = loop {
            let candidate = format!("{SUPPORT_CONSTANT_PREFIX}{index}");
            if !self.creature.neurons.iter().any(|n| n.uuid == candidate) {
                break candidate;
            }
            index += 1;
        };
        self.creature.neurons.push(NeuronExport {
            id: None,
            neuron_type: "constant".to_string(),
            uuid: uuid.clone(),
            bias,
            squash: None,
            tags: None,
            frozen: None,
        });
        uuid
    }

    /// Remove, recursively, every non-output neuron nothing reads.
    ///
    /// A hidden or constant neuron with no outward edge cannot influence an
    /// output, so it and its inward edges go — which can strand its feeders,
    /// so the sweep repeats until nothing more is dead. Output neurons stay
    /// whatever happens to their edges: the declared output width is the
    /// caller's contract, not cleanup's to change.
    fn remove_dead_structure(&mut self) -> Result<bool, CleanupError> {
        let mut changed = false;
        loop {
            let has_outward: HashSet<&str> = self
                .creature
                .synapses
                .iter()
                .map(|s| s.from_uuid.as_str())
                .collect();

            let mut dead: HashSet<String> = HashSet::new();
            for neuron in &self.creature.neurons {
                if kind_of(neuron)? != Kind::Output && !has_outward.contains(neuron.uuid.as_str()) {
                    dead.insert(neuron.uuid.clone());
                }
            }
            if dead.is_empty() {
                return Ok(changed);
            }

            for synapse in &self.creature.synapses {
                if dead.contains(&synapse.to_uuid) {
                    self.removed_synapses.push(SynapseKey {
                        from_uuid: synapse.from_uuid.clone(),
                        to_uuid: synapse.to_uuid.clone(),
                        role: role_of(synapse),
                    });
                }
            }
            self.creature
                .synapses
                .retain(|s| !dead.contains(&s.to_uuid));

            for neuron in &self.creature.neurons {
                if dead.contains(&neuron.uuid) {
                    self.removed_neurons.push(neuron.uuid.clone());
                }
            }
            self.creature.neurons.retain(|n| !dead.contains(&n.uuid));
            changed = true;
        }
    }

    /// Fold the first hidden neuron that has nothing left to sum.
    ///
    /// With no inward edge the neuron's activation is `squash(bias)` on every
    /// record, so it is a constant wearing a hidden neuron's clothes. The value
    /// moves into the weights of its outward edges — exact in real arithmetic,
    /// because each target reads `activation · weight` — and the neuron itself
    /// becomes, or is replaced by, a bias-1 support constant.
    ///
    /// In `f32` the move can shift a term by one ulp (the forward pass computes
    /// `f32(value) · f32(w)`, the folded edge `1 · f32(w · value)`), which an
    /// `IF` whose selector cancels, or a discontinuous squash, turns into a
    /// different answer. So where the neuron's value reaches such a decision
    /// and any outward term would not be bit-identical, the fold is made in
    /// place instead (Issue #826): the neuron becomes a constant kept at its own
    /// `f32` value, edges untouched, as [`Engine::normalise_constants`] keeps a
    /// reaching constant (Issues #819, #820). It is still listed on
    /// `folded_neurons`: the hidden neuron is gone either way.
    ///
    /// A neuron with an outward edge into a target listed at or before it is
    /// not folded (Issue #815). That edge is a back edge, read one tick late —
    /// 0 on a fresh network, the previous record's value otherwise — and the
    /// fold turns the neuron into a constant that canonical ordering lists
    /// ahead of the hidden neurons, so its value would arrive in the same tick
    /// and the target would compute a different function of the record stream.
    /// This is the boundary [`Engine::splice_identity_neurons`] names, drawn
    /// here by listing position rather than by `forwardOnly`, so a creature
    /// whose edges all point forwards folds exactly as before.
    ///
    /// Such a neuron cannot stay with no inward edge either: final validation
    /// refuses a hidden neuron nothing feeds. So it stays hidden and gains a
    /// zero-weight untyped edge from a support constant (an existing one, else
    /// a minted one — the same repair [`Engine::restore_if_role`] makes for an
    /// `IF` branch). The forward pass then computes `bias + 1 · 0`, the same
    /// pre-activation as before, so the activation is unchanged. The repair is
    /// not a fold: the neuron is not listed on `folded_neurons`, and no public
    /// record list names it.
    ///
    /// The one-term repair is exact for the scalar squashes and for `MINIMUM`
    /// and `MAXIMUM`, which compute `bias` from `1 · 0` just as they do
    /// from no terms (see [`zero_inward_activation`]). `IF`, which needs its
    /// three roles, cannot be kept exact with one term, but it never reaches
    /// here: `repair_if_neurons` runs first in every pass and both `IfRepair`
    /// policies flatten a zero-inward `IF` to `IDENTITY`, which is then fed or
    /// folded like any `IDENTITY`. The `IF` arm below is defensive only.
    ///
    /// One fold per call: the choice of which support constant to reuse depends
    /// on the constants present, so folds are applied one at a time and the
    /// fixed-point loop comes back for the next.
    fn fold_zero_inward_hidden(&mut self) -> Result<bool, CleanupError> {
        let fed: HashSet<&str> = self
            .creature
            .synapses
            .iter()
            .map(|s| s.to_uuid.as_str())
            .collect();

        let position = listing_positions(&self.creature);

        let mut folding = None;
        for neuron in &self.creature.neurons {
            if kind_of(neuron)? == Kind::Hidden && !fed.contains(neuron.uuid.as_str()) {
                let squash = squash_of(neuron)?;
                if is_read_late(&self.creature, &position, &neuron.uuid) {
                    // Unreachable in practice (`repair_if_neurons` flattened any
                    // zero-inward `IF` earlier in this pass). `IF` needs its
                    // three roles, so one zero-weight term would not
                    // reproduce it; leave it untouched.
                    if squash == SquashType::If {
                        continue;
                    }
                    // A neuron that is `0` on every record is `0` a tick late
                    // too, so the ordinary fold is exact.
                    if zero_inward_activation(squash, neuron.bias) != 0.0 {
                        let uuid = neuron.uuid.clone();
                        self.feed_with_zero_weight(&uuid);
                        return Ok(true);
                    }
                }
                folding = Some((neuron.uuid.clone(), squash, neuron.bias));
                break;
            }
        }
        let Some((uuid, squash, bias)) = folding else {
            return Ok(false);
        };

        // The value the forward pass computes for this neuron — see
        // [`zero_inward_activation`], which mirrors `CompiledNetwork::activate`
        // for a neuron with no synapses rather than assuming `apply_squash`
        // covers the aggregates.
        let value = f64::from(zero_inward_activation(squash, bias));
        if !value.is_finite() {
            return Err(CleanupError::NonFiniteBias { uuid });
        }

        // Issue #826: the forward pass computed `f32(value) · f32(w)` for each
        // outward edge, while the fold computes `1 · f32(w · value)`, one ulp
        // away at times. Where the neuron's value reaches a decision and any
        // moved term would not be bit-identical, keep the value in the neuron
        // itself: it becomes a constant at its own (exact `f32`) bias with its
        // edges untouched, and `normalise_constants` leaves it there for the
        // same reason. `apply_limit_range(Identity, ..)` is a no-op on `value`
        // (finite `f32`, within `±F32_LARGE`), so the constant's forward value
        // is `value` itself.
        // Issue #908: a zero-valued fold must never rescale its outward
        // edges (multiplying by zero would manufacture zero-weight
        // synapses); it converts in place at bias 0, edges untouched —
        // exact for every target, aggregate term counts included.
        if value == 0.0
            || (reaches_decision(&self.creature).contains(&uuid)
                && self
                    .creature
                    .synapses
                    .iter()
                    .filter(|s| s.from_uuid == uuid)
                    .any(|s| !rescale_term_is_exact(value, s.weight)))
        {
            for neuron in &mut self.creature.neurons {
                if neuron.uuid == uuid {
                    neuron.neuron_type = "constant".to_string();
                    neuron.squash = None;
                    neuron.bias = value;
                }
            }
            self.folded_neurons.push(uuid);
            return Ok(true);
        }

        match self.reusable_support_constant(&uuid, value)? {
            Some(support) => {
                self.repoint_outward(&uuid, &support, value)?;
                self.creature.neurons.retain(|n| n.uuid != uuid);
            }
            None => {
                self.scale_outward(&uuid, value)?;
                for neuron in &mut self.creature.neurons {
                    if neuron.uuid == uuid {
                        neuron.neuron_type = "constant".to_string();
                        neuron.squash = None;
                        neuron.bias = SUPPORT_CONSTANT_BIAS;
                    }
                }
            }
        }
        self.folded_neurons.push(uuid);
        Ok(true)
    }

    /// The support constant `uuid`'s outward edges can move onto, if any.
    ///
    /// Reuse is the invariant (Ockham #180) — a fold must not proliferate
    /// constants — but only where every edge that would land on an existing
    /// edge can merge **exactly**. Where it cannot, the neuron keeps its own
    /// support node: correctness outranks the constant budget.
    ///
    /// `scale` is the factor the fold multiplies each moved weight by (the
    /// neuron's value), so a sum merge onto an existing edge is judged on the
    /// term that would actually land (Issue #826).
    fn reusable_support_constant(
        &self,
        uuid: &str,
        scale: f64,
    ) -> Result<Option<String>, CleanupError> {
        let squashes = self.squash_map()?;
        // The bias test excludes a constant `normalise_constants` kept at its
        // own bias (Issue #819), and stops a fold landing a value on a constant
        // that is not worth 1.
        let candidates: Vec<String> = self
            .creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "constant" && n.bias == SUPPORT_CONSTANT_BIAS)
            .map(|n| n.uuid.clone())
            .collect();

        for candidate in candidates {
            if self.can_repoint_onto(uuid, &candidate, &squashes, scale) {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    /// Rescaling/repointing a constant must not undo the frozen exclusions
    /// used by the legacy constant-fold and constant-merge stages.
    fn constant_rewrite_allowed(&self, uuid: &str) -> bool {
        let Some(tags) = &self.tags else {
            return true;
        };
        !tags.frozen_neurons.contains(uuid)
            && self
                .creature
                .synapses
                .iter()
                .filter(|s| s.from_uuid == uuid)
                .all(|s| !tags.synapse_frozen(s) && !tags.frozen_neurons.contains(&s.to_uuid))
    }

    /// Would moving every outward edge of `from` onto `onto` stay exact?
    ///
    /// `scale` is the factor each moved weight is multiplied by on arrival: `1.0`
    /// for the constant cap, the neuron's value for a fold. A collision at a
    /// summing target is also refused when the merged term matters to a decision
    /// (the target's value reaches an `IF` condition or a discontinuous squash,
    /// or the edge is an `IF` condition) unless the merged sum is provably
    /// bit-identical in `f32` (Issue #826,
    /// [`Engine::decision_sum_merge_is_exact`]): the two edges must be that
    /// sum's only terms, and the target's bias seed is part of the check.
    fn can_repoint_onto(
        &self,
        from: &str,
        onto: &str,
        squashes: &HashMap<String, SquashType>,
        scale: f64,
    ) -> bool {
        if !self.constant_rewrite_allowed(from) {
            return false;
        }
        if let Some(tags) = &self.tags {
            for moved in self
                .creature
                .synapses
                .iter()
                .filter(|s| s.from_uuid == from)
            {
                // A merge must not change the protected edge already at its
                // destination.
                if self.creature.synapses.iter().any(|existing| {
                    existing.to_uuid == moved.to_uuid
                        && tags.synapse_frozen(existing)
                        && existing.from_uuid == onto
                        && role_of(existing) == role_of(moved)
                }) {
                    return false;
                }
            }
        }
        let reaching = reaches_decision(&self.creature);
        let mut landing: HashMap<(String, SynapseType), f64> = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid == onto)
            .filter_map(|s| {
                squashes.get(&s.to_uuid).map(|sq| {
                    (
                        (s.to_uuid.clone(), canonical_role(*sq, role_of(s))),
                        s.weight,
                    )
                })
            })
            .collect();

        for synapse in self
            .creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid == from)
        {
            let Some(target_squash) = squashes.get(&synapse.to_uuid) else {
                return false;
            };
            let role = canonical_role(*target_squash, role_of(synapse));
            let key = (synapse.to_uuid.clone(), role);
            let added = synapse.weight * scale;
            let existing = landing.get(&key).copied();
            // Track the weight the key holds after this edge lands, so a second
            // moving edge on the same key is judged against the running sum.
            landing.insert(key, existing.map_or(added, |e| e + added));
            if let Some(existing) = existing
                && merge_rule(*target_squash) == MergeRule::Sum
                && (reaching.contains(&synapse.to_uuid) || role == SynapseType::Condition)
                && !self.decision_sum_merge_is_exact(
                    synapse,
                    role,
                    *target_squash,
                    scale,
                    existing,
                    added,
                    squashes,
                )
            {
                return false;
            }
            // Issue #908: a landed edge that would cancel the key's weight to
            // exactly zero must not be manufactured as a zero-weight synapse;
            // the repoint declines and the constant survives (correctness
            // outranks the budget).
            if let Some(existing) = existing
                && merge_rule(*target_squash) == MergeRule::Sum
                && existing + added == 0.0
            {
                return false;
            }
        }
        true
    }

    /// Whether merging `added` onto the `existing` edge of `synapse`'s key leaves
    /// the sum the target accumulates for that key bit-identical (Issue #826).
    ///
    /// The forward pass does not add the two terms alone: it seeds the sum
    /// with the target's `f32` bias (`simd::scalar::weighted_sum`) — or with
    /// `0` for an `IF` role sum, whose bias is added after the branch — and adds
    /// every other inward term of the key too. Only the case that can be decided
    /// without inputs is allowed: the two edges are the key's **only** terms,
    /// each term reaches the target bit-identically (a bias-1 host reads
    /// `f32(existing)`; a moved edge reads `f32(added)` only when the fold's
    /// rescale is exact), and [`sum_merge_is_exact`] holds for that seed in
    /// either order. Anything else is refused.
    #[allow(clippy::too_many_arguments)]
    fn decision_sum_merge_is_exact(
        &self,
        synapse: &SynapseExport,
        role: SynapseType,
        target_squash: SquashType,
        scale: f64,
        existing: f64,
        added: f64,
        squashes: &HashMap<String, SquashType>,
    ) -> bool {
        let terms = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == synapse.to_uuid)
            .filter(|s| {
                squashes
                    .get(&s.to_uuid)
                    .is_some_and(|sq| canonical_role(*sq, role_of(s)) == role)
            })
            .count();
        if terms != 2 || !rescale_term_is_exact(scale, synapse.weight) {
            return false;
        }
        let seed = if target_squash == SquashType::If {
            0.0
        } else {
            let Some(target) = self
                .creature
                .neurons
                .iter()
                .find(|n| n.uuid == synapse.to_uuid)
            else {
                return false;
            };
            target.bias as f32
        };
        sum_merge_is_exact(seed, existing, added)
    }

    /// Multiply every outward weight of `uuid` by `scale`.
    fn scale_outward(&mut self, uuid: &str, scale: f64) -> Result<(), CleanupError> {
        for synapse in &mut self.creature.synapses {
            if synapse.from_uuid != uuid {
                continue;
            }
            synapse.weight *= scale;
            if !synapse.weight.is_finite() {
                return Err(CleanupError::NonFiniteWeight {
                    from_uuid: synapse.from_uuid.clone(),
                    to_uuid: synapse.to_uuid.clone(),
                    weight: synapse.weight,
                });
            }
        }
        Ok(())
    }

    /// Move every outward edge of `from` onto `onto`, scaling as it goes.
    fn repoint_outward(&mut self, from: &str, onto: &str, scale: f64) -> Result<(), CleanupError> {
        let mut moving: Vec<SynapseExport> = Vec::new();
        let mut kept: Vec<SynapseExport> = Vec::new();
        for synapse in self.creature.synapses.drain(..) {
            if synapse.from_uuid == from {
                moving.push(synapse);
            } else {
                kept.push(synapse);
            }
        }
        self.creature.synapses = kept;

        for mut synapse in moving {
            let original = self.tags.as_ref().map(|_| synapse.clone());
            synapse.from_uuid = onto.to_string();
            if let (Some(tags), Some(original)) = (self.tags.as_mut(), original.as_ref()) {
                tags.merge_synapses(&synapse, &[original]);
            }
            synapse.weight *= scale;
            if !synapse.weight.is_finite() {
                return Err(CleanupError::NonFiniteWeight {
                    from_uuid: synapse.from_uuid.clone(),
                    to_uuid: synapse.to_uuid.clone(),
                    weight: synapse.weight,
                });
            }
            self.insert_edge(synapse)?;
        }
        Ok(())
    }

    /// Add one edge, merging it into the edge already occupying its key.
    fn insert_edge(&mut self, synapse: SynapseExport) -> Result<(), CleanupError> {
        let target_squash = self.squash_of_uuid(&synapse.to_uuid)?;
        let role = canonical_role(target_squash, role_of(&synapse));

        let existing = self.creature.synapses.iter().position(|s| {
            s.from_uuid == synapse.from_uuid
                && s.to_uuid == synapse.to_uuid
                && canonical_role(target_squash, role_of(s)) == role
        });

        let Some(index) = existing else {
            self.creature.synapses.push(synapse);
            return Ok(());
        };

        let source_bias = self.constant_bias(&synapse.from_uuid);
        let merged = merge_weights(
            merge_rule(target_squash),
            self.creature.synapses[index].weight,
            synapse.weight,
            source_bias,
            &synapse,
            target_squash,
        )?;
        self.creature.synapses[index].weight = merged;
        self.removed_synapses.push(SynapseKey {
            from_uuid: synapse.from_uuid,
            to_uuid: synapse.to_uuid,
            role,
        });
        Ok(())
    }

    /// Splice out every hidden `IDENTITY` neuron that can go exactly
    /// (Issue #688).
    ///
    /// An `IDENTITY` neuron forwards `bias + Σ w·a` and nothing else, so each
    /// `(source → target)` pair it sits between is the single edge
    /// `w_in · w_out`, and the constant it adds is `w_out · bias` at each
    /// target. Rewire those and the neuron has nothing left to say. One sweep
    /// in creature neuron order per pass; the fixed-point loop comes back for
    /// whatever the sweep made spliceable.
    ///
    /// Off unless the caller asked for it — [`CleanupOptions::splice_identity`]
    /// — so the parity captures are untouched, and off in a **recurrent**
    /// creature whatever the caller asked for. A back edge is read one tick
    /// late; rewiring its source straight into the relay's target would deliver
    /// the value in the same tick instead, which is a different function of the
    /// record stream. `forwardOnly` is every creature this fleet trains, and it
    /// is the same boundary [`Engine::remove_dead_structure`] names for the
    /// same reason: cleanup does not widen a rewrite past what it can prove.
    fn splice_identity_neurons(&mut self) -> Result<bool, CleanupError> {
        if !self.options.splice_identity || !self.creature.forward_only {
            return Ok(false);
        }

        let mut candidates = Vec::new();
        for neuron in &self.creature.neurons {
            // Observation neurons are not listed here at all, and an output or
            // a constant is never cleanup's to remove.
            if kind_of(neuron)? == Kind::Hidden && squash_of(neuron)? == SquashType::Identity {
                candidates.push(neuron.uuid.clone());
            }
        }

        let mut changed = false;
        for uuid in candidates {
            let Some(plan) = self.plan_splice(&uuid, Some(MAX_NET_NEW_SYNAPSES_PER_SPLICE))? else {
                continue;
            };
            self.apply_splice(plan);
            changed = true;
        }
        Ok(changed)
    }

    /// Work out what splicing `uuid` would do, or answer `None` because it must
    /// stay.
    ///
    /// The neuron stays when any one of these holds — each of them a case where
    /// the rewire would change what the creature computes, or cost more than
    /// the neuron is worth:
    ///
    /// | Refusal | Why |
    /// |---|---|
    /// | a target that does not sum its inward terms, unless the neuron has exactly one inward edge and bias `0` | a `MINIMUM`/`MAXIMUM` target reduces its whole range, so two terms — or one term plus a bias — cannot become the single term one edge carries |
    /// | an `IF` target and a bias, in a creature carrying no support constant | the `IF` adds its bias to **whichever** branch runs, so the relay's constant has to ride a role-scoped edge instead of the target's bias — and minting a node to retire one is no gain |
    /// | a rewired edge landing on an existing one that [`merge_weights`] will not merge | cleanup's own rule: an extreme merge needs a constant source, and an exact-zero sum is never manufactured |
    /// | a rewired or support-edge weight that is exactly zero (a `±0.0` relay edge, or an underflowing product) | the #908 invariant: a splice never manufactures an exact-zero synapse; the zero-weight prune owns the existing zero |
    /// | a product, bias fold or merged weight the forward pass cannot carry ([`representable`]) | the compiled network computes in `f32`, so a value past that range reaches it as an infinity |
    /// | more than [`MAX_NET_NEW_SYNAPSES_PER_SPLICE`] net new synapses | the score's 10:1 neuron-to-synapse ratio: past nine, the trade stops paying |
    ///
    /// # Errors
    ///
    /// Returns [`CleanupError::UnknownEndpoint`] when an edge names a target
    /// the creature does not carry, and [`CleanupError::Creature`] when a
    /// neuron declares a squash name this crate does not know.
    fn plan_splice(
        &self,
        uuid: &str,
        max_net_new_synapses: Option<usize>,
    ) -> Result<Option<SplicePlan>, CleanupError> {
        let Some(neuron) = self.creature.neurons.iter().find(|n| n.uuid == uuid) else {
            return Ok(None);
        };
        let bias = neuron.bias;

        let inward: Vec<SynapseExport> = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == uuid)
            .cloned()
            .collect();
        let outward: Vec<SynapseExport> = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid == uuid)
            .cloned()
            .collect();
        // Neither end is this pass's business: a neuron with nothing inward is
        // `fold_zero_inward_hidden`'s constant, and one with nothing outward is
        // `remove_dead_structure`'s dead node.
        if inward.is_empty() || outward.is_empty() {
            return Ok(None);
        }
        // A neuron on **both** ends of one edge would be rewired into itself,
        // naming a neuron the splice has just removed. Only a recurrent
        // creature can carry such an edge, which `splice_identity_neurons`
        // already refuses wholesale — restated here so the plan cannot depend
        // on that gate staying where it is.
        if inward.iter().any(|s| s.from_uuid == uuid) {
            return Ok(None);
        }

        // Where a role-scoped bias can go, if one has to. `normalise_constants`
        // runs before the splice in every pass, so a constant is
        // worth 1 unless it was kept for Issue #819; the bias filter below is
        // what guarantees `1 · w` is the term the weight names.
        let support: Option<String> = self
            .creature
            .neurons
            .iter()
            .find(|n| n.neuron_type == "constant" && n.bias == SUPPORT_CONSTANT_BIAS)
            .map(|n| n.uuid.clone());

        let squashes = self.squash_map()?;
        let mut targets: Vec<SquashType> = Vec::with_capacity(outward.len());
        for out in &outward {
            let Some(target_squash) = squashes.get(&out.to_uuid).copied() else {
                return Err(CleanupError::UnknownEndpoint {
                    uuid: out.to_uuid.clone(),
                });
            };
            if !sums_inward_terms(target_squash) {
                if inward.len() != 1 || bias != 0.0 {
                    return Ok(None);
                }
            } else if target_squash == SquashType::If && bias != 0.0 && support.is_none() {
                return Ok(None);
            }
            targets.push(target_squash);
        }

        let mut synapses: Vec<SynapseExport> = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid != uuid && s.to_uuid != uuid)
            .cloned()
            .collect();
        let mut planned_tags = self.tags.clone();
        let removed = self.creature.synapses.len() - synapses.len();
        let before = synapses.len();

        for (out, target_squash) in outward.iter().zip(targets.iter().copied()) {
            // Only an `IF` can tell roles apart, and the role a rewired edge
            // plays there is the one the edge it replaces played.
            // `canonicalise` strips it everywhere else.
            let role = if target_squash == SquashType::If {
                out.synapse_type.clone()
            } else {
                None
            };

            for feed in &inward {
                let weight = feed.weight * out.weight;
                // Issue #909: the #908 invariant - a splice never manufactures an exact-zero edge.
                if weight == 0.0 || !representable(weight) {
                    return Ok(None);
                }
                let rewired = SynapseExport {
                    from_uuid: feed.from_uuid.clone(),
                    to_uuid: out.to_uuid.clone(),
                    weight,
                    synapse_type: role.clone(),
                    frozen: None,
                };
                if let Some(tags) = planned_tags.as_mut() {
                    tags.merge_synapses(&rewired, &[feed, out]);
                }
                let constant_source = self.constant_bias(&rewired.from_uuid);
                if plan_edge(&mut synapses, rewired, target_squash, constant_source).is_none() {
                    return Ok(None);
                }
            }

            // An `IF` adds its bias to whichever branch runs, so the relay's
            // constant cannot go into the target's bias — a bias-1 support
            // constant on an edge into the **same role** contributes
            // `w_out · bias` to that arm and to no other, which is what the
            // relay contributed.
            if target_squash == SquashType::If && bias != 0.0 {
                let weight = out.weight * bias;
                // Issue #909: the #908 invariant - a splice never manufactures an exact-zero edge.
                if weight == 0.0 || !representable(weight) {
                    return Ok(None);
                }
                let from_uuid = support
                    .clone()
                    .expect("the qualification loop refused an IF target without one");
                let carried = SynapseExport {
                    from_uuid,
                    to_uuid: out.to_uuid.clone(),
                    weight,
                    synapse_type: role.clone(),
                    frozen: None,
                };
                if plan_edge(
                    &mut synapses,
                    carried,
                    target_squash,
                    Some(SUPPORT_CONSTANT_BIAS),
                )
                .is_none()
                {
                    return Ok(None);
                }
            }
        }

        // `saturating_sub` because a splice that removes more edges than it
        // adds is free: the rule is a ceiling, not a floor.
        if max_net_new_synapses
            .is_some_and(|limit| (synapses.len() - before).saturating_sub(removed) > limit)
        {
            return Ok(None);
        }

        let mut bias_deltas: Vec<(String, f64)> = Vec::new();
        if bias != 0.0 {
            for (out, target_squash) in outward.iter().zip(targets.iter().copied()) {
                // An `IF` took its share on the role-scoped support edge above,
                // and an aggregate target only ever sees a bias-`0` relay.
                if target_squash == SquashType::If {
                    continue;
                }
                let delta = out.weight * bias;
                if !representable(delta) {
                    return Ok(None);
                }
                match bias_deltas.iter_mut().find(|(t, _)| t == &out.to_uuid) {
                    Some(entry) => entry.1 += delta,
                    None => bias_deltas.push((out.to_uuid.clone(), delta)),
                }
            }
            for (target, delta) in &bias_deltas {
                let Some(neuron) = self.creature.neurons.iter().find(|n| &n.uuid == target) else {
                    return Err(CleanupError::UnknownEndpoint {
                        uuid: target.clone(),
                    });
                };
                if !representable(neuron.bias + delta) {
                    return Ok(None);
                }
            }
        }

        Ok(Some(SplicePlan {
            tags: planned_tags,
            uuid: uuid.to_string(),
            synapses,
            bias_deltas,
        }))
    }

    /// Commit a plan [`Engine::plan_splice`] already proved exact.
    fn apply_splice(&mut self, plan: SplicePlan) {
        self.tags = plan.tags;
        self.creature.synapses = plan.synapses;
        for (target, delta) in plan.bias_deltas {
            for neuron in &mut self.creature.neurons {
                if neuron.uuid == target {
                    neuron.bias += delta;
                }
            }
        }
        self.creature.neurons.retain(|n| n.uuid != plan.uuid);
        self.spliced_neurons.push(plan.uuid);
    }

    /// Hold the constant support invariants: no squash, bias exactly 1, and no
    /// more than [`MAX_SUPPORT_CONSTANTS`] of them.
    ///
    /// A constant of value `b` is a bias-1 constant whose readers each scale by
    /// `b`. The rescale is exact in real arithmetic, but the rescaled edge rounds
    /// the f64 product `w · b` once to `f32`, where the forward pass rounded
    /// `f32(b) · f32(w)`, so a term can move by one ulp (Issue #814). A constant
    /// whose value reaches an `IF` condition or a discontinuous-squash neuron keeps
    /// its bias unless every rescaled term is bit-identical (Issues #819 and
    /// #820); `compact_creature`'s
    /// exactness probe remains as defence in depth. Folding one constant's
    /// edges onto another is exact, since both deliver the same `1`.
    /// Unreferenced constants are not this pass's business —
    /// [`Engine::remove_dead_structure`] has already taken them, by the same
    /// rule it takes any dead node.
    fn normalise_constants(&mut self) -> Result<bool, CleanupError> {
        let mut changed = false;

        for neuron in &mut self.creature.neurons {
            if neuron.neuron_type == "constant"
                && neuron.squash.is_some()
                && !self
                    .tags
                    .as_ref()
                    .is_some_and(|tags| tags.frozen_neurons.contains(&neuron.uuid))
            {
                neuron.squash = None;
                changed = true;
            }
        }

        // A constant whose value reaches an `IF` condition or a discontinuous-squash
        // neuron keeps its bias when any rescaled term would not be
        // bit-identical in f32 (Issues #819 and #820): a term that cancels
        // exactly can flip the branch on one ulp.
        let reaching = reaches_decision(&self.creature);
        let rescale: Vec<(String, f64)> = self
            .creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "constant" && n.bias != SUPPORT_CONSTANT_BIAS)
            // Issue #908: a bias-0 constant is never rescaled — multiplying
            // its outward edges by zero would manufacture zero-weight
            // synapses, and `1.0 · 0.0` already reads exactly zero.
            .filter(|n| n.bias != 0.0)
            .filter(|n| self.constant_rewrite_allowed(&n.uuid))
            .filter(|n| {
                !reaching.contains(&n.uuid)
                    || self
                        .creature
                        .synapses
                        .iter()
                        .filter(|s| s.from_uuid == n.uuid)
                        .all(|s| rescale_term_is_exact(n.bias, s.weight))
            })
            .map(|n| (n.uuid.clone(), n.bias))
            .collect();
        for (uuid, bias) in rescale {
            self.scale_outward(&uuid, bias)?;
            for neuron in &mut self.creature.neurons {
                if neuron.uuid == uuid {
                    neuron.bias = SUPPORT_CONSTANT_BIAS;
                }
            }
            self.rescaled_constants.push(uuid);
            changed = true;
        }

        changed |= self.enforce_constant_cap()?;
        Ok(changed)
    }

    /// Merge surplus constants into a surviving one until at most
    /// [`MAX_SUPPORT_CONSTANTS`] remain.
    ///
    /// A constant kept at its own bias (Issue #819) is neither a surplus nor a
    /// host: `repoint_outward(.., 1.0)` is only exact between bias-1 constants.
    /// It still counts towards the cap, so [`CleanupOutcome::surplus_constants`]
    /// names any constant left over. Surplus and host are both chosen from the
    /// bias-1 constants alone, so a kept constant listed anywhere never stops an
    /// exact merge between two support constants.
    ///
    /// A merge that cannot be made exactly — a sum into a
    /// target that reaches a decision (or into an `IF` condition) whose
    /// bias-seeded `f32` sum is not provably bit-identical (Issue #826) — is skipped: the next host
    /// is tried, and otherwise its constant survives. The budget is an invariant of
    /// the canonical form,
    /// not a licence to change what the creature computes.
    fn enforce_constant_cap(&mut self) -> Result<bool, CleanupError> {
        let mut changed = false;
        loop {
            let constants: Vec<String> = self
                .creature
                .neurons
                .iter()
                .filter(|n| n.neuron_type == "constant")
                .map(|n| n.uuid.clone())
                .collect();
            if constants.len() <= MAX_SUPPORT_CONSTANTS {
                return Ok(changed);
            }

            // Only bias-1 support constants move or host: `repoint_outward(.., 1.0)`
            // is exact between those alone. A kept constant counts in the total
            // above but never takes either role, so the hosts are the first
            // `MAX_SUPPORT_CONSTANTS - kept` supports (at least one) and every
            // later support is a surplus candidate. With no kept constant this is
            // the positional rule (first three host, the rest are surplus).
            let supports: Vec<&String> = constants
                .iter()
                .filter(|uuid| self.is_support_constant(uuid))
                .collect();
            let kept = constants.len() - supports.len();
            let host_slots = MAX_SUPPORT_CONSTANTS.saturating_sub(kept).max(1);

            let squashes = self.squash_map()?;
            let mut merged = false;
            'surplus: for surplus in supports.iter().skip(host_slots) {
                for host in supports.iter().take(host_slots) {
                    if !self.can_repoint_onto(surplus, host, &squashes, 1.0) {
                        continue;
                    }
                    self.repoint_outward(surplus, host, 1.0)?;
                    self.creature.neurons.retain(|n| &n.uuid != *surplus);
                    self.merged_constants.push((*surplus).clone());
                    merged = true;
                    changed = true;
                    break 'surplus;
                }
            }
            if !merged {
                return Ok(changed);
            }
        }
    }

    /// Put the creature in canonical form: one edge per readable key, the
    /// computational slice as constants then hiddens, and the synapses sorted
    /// by `(from, to, role)`.
    fn canonicalise(&mut self) -> Result<bool, CleanupError> {
        let squashes = self.squash_map()?;
        let mut changed = false;

        // A role only means something to an `IF`. Anywhere else it is noise
        // that would make two readings of the same edge look distinct.
        for synapse in &mut self.creature.synapses {
            let Some(target_squash) = squashes.get(&synapse.to_uuid) else {
                return Err(CleanupError::UnknownEndpoint {
                    uuid: synapse.to_uuid.clone(),
                });
            };
            if *target_squash != SquashType::If && synapse.synapse_type.is_some() {
                let original = self.tags.as_ref().map(|_| synapse.clone());
                synapse.synapse_type = None;
                if let (Some(tags), Some(original)) = (self.tags.as_mut(), original.as_ref()) {
                    tags.normalise_synapse_role(original, synapse);
                }
                changed = true;
            }
        }

        changed |= self.coalesce_synapses(&squashes)?;
        changed |= self.order_neurons()?;
        changed |= self.sort_synapses()?;
        Ok(changed)
    }

    /// Sum (or, at a `MINIMUM` / `MAXIMUM` target, select) the edges that share
    /// one readable key, keeping the first occurrence's position.
    ///
    /// Unlike the constant cap and the fold, this is deliberately not guarded by
    /// [`Engine::decision_sum_merge_is_exact`] (Issue #826): duplicate rows must merge to pass
    /// final validation, and they are the caller's own, not a rewrite cleanup
    /// chose to make.
    fn coalesce_synapses(
        &mut self,
        squashes: &HashMap<String, SquashType>,
    ) -> Result<bool, CleanupError> {
        let rows = std::mem::take(&mut self.creature.synapses);
        let result = coalesce_synapse_rows(
            rows,
            false,
            |synapse| {
                let squash = squashes.get(&synapse.to_uuid).copied().ok_or_else(|| {
                    CleanupError::UnknownEndpoint {
                        uuid: synapse.to_uuid.clone(),
                    }
                })?;
                Ok((
                    synapse.from_uuid.clone(),
                    synapse.to_uuid.clone(),
                    canonical_role(squash, role_of(synapse)),
                ))
            },
            |existing, synapse| {
                let target_squash = squashes[&synapse.to_uuid];
                existing.weight = merge_weights(
                    merge_rule(target_squash),
                    existing.weight,
                    synapse.weight,
                    self.constant_bias(&synapse.from_uuid),
                    synapse,
                    target_squash,
                )?;
                Ok(())
            },
        )?;
        let changed = !result.removed.is_empty();
        self.removed_synapses.extend(result.removed);
        self.creature.synapses = result.kept;
        Ok(changed)
    }

    /// List the computational slice as constants, then hiddens, then the
    /// outputs — validation rule 11's order, and the one the forward pass
    /// reads. Relative order within each group is preserved, which is what
    /// keeps a `forwardOnly` creature's edges pointing forwards.
    fn order_neurons(&mut self) -> Result<bool, CleanupError> {
        let before = self.creature.neurons.clone();
        let mut ordered: Vec<NeuronExport> = Vec::with_capacity(before.len());
        for wanted in [Kind::Constant, Kind::Hidden, Kind::Output] {
            for neuron in &before {
                if kind_of(neuron)? == wanted {
                    ordered.push(neuron.clone());
                }
            }
        }
        let changed = ordered != before;
        self.creature.neurons = ordered;
        Ok(changed)
    }

    /// Sort the synapses into `(from, to, role)` index order — validation
    /// rule 25, and what makes two equivalent creatures compare equal.
    ///
    /// Reuses [`sort_synapses_canonically`], the single home of that order
    /// (Issue #577), rather than restating its key; the comparison is only here
    /// to tell the fixed-point loop whether the order actually moved.
    fn sort_synapses(&mut self) -> Result<bool, CleanupError> {
        let before = self.creature.synapses.clone();
        sort_synapses_canonically(&mut self.creature);
        Ok(self.creature.synapses != before)
    }
}

/// Shared duplicate-row traversal. The owning operation supplies its frozen
/// identity/weight policy: canonical cleanup and legacy ingestion intentionally
/// differ on untyped IF edges and aggregate duplicate weights.
pub(crate) struct CoalescedSynapses {
    pub kept: Vec<SynapseExport>,
    pub removed: Vec<SynapseKey>,
    pub source_rows: Vec<Vec<usize>>,
}

/// Shared first-occurrence grouping for cleanup, ingestion and indexed preflight.
pub(crate) struct FirstOccurrence<K> {
    seen: HashMap<K, usize>,
}
impl<K: Eq + std::hash::Hash> FirstOccurrence<K> {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            seen: HashMap::with_capacity(capacity),
        }
    }
    /// Existing survivor position, or insert the next survivor on first sight.
    pub(crate) fn track(&mut self, key: K) -> Option<usize> {
        let next = self.seen.len();
        match self.seen.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => Some(*entry.get()),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(next);
                None
            }
        }
    }
}

pub(crate) fn coalesce_synapse_rows(
    rows: Vec<SynapseExport>,
    track_lineage: bool,
    mut key_for: impl FnMut(&SynapseExport) -> Result<(String, String, SynapseType), CleanupError>,
    mut merge: impl FnMut(&mut SynapseExport, &SynapseExport) -> Result<(), CleanupError>,
) -> Result<CoalescedSynapses, CleanupError> {
    let mut seen = FirstOccurrence::with_capacity(rows.len());
    let mut kept: Vec<SynapseExport> = Vec::with_capacity(rows.len());
    let mut removed = Vec::new();
    let mut source_rows: Vec<Vec<usize>> = Vec::new();
    for (row, synapse) in rows.into_iter().enumerate() {
        let key = key_for(&synapse)?;
        let role = key.2;
        if let Some(index) = seen.track(key) {
            merge(&mut kept[index], &synapse)?;
            if track_lineage {
                source_rows[index].push(row);
            }
            removed.push(SynapseKey {
                from_uuid: synapse.from_uuid,
                to_uuid: synapse.to_uuid,
                role,
            });
        } else {
            kept.push(synapse);
            if track_lineage {
                source_rows.push(vec![row]);
            }
        }
    }
    Ok(CoalescedSynapses {
        kept,
        removed,
        source_rows,
    })
}

/// Whether moving a constant's value into an outward edge of weight `weight`
/// leaves the `f32` term the forward pass computes bit-identical (Issue #819).
///
/// Before, the term is `limit(f32(value)) · f32(weight)`; after, it is
/// `limit(1) · f32(weight · value)`. Each is a product of two `f32`s, which an
/// `f64` holds exactly, so comparing the exact products covers a separate
/// multiply and a fused multiply-add alike.
fn rescale_term_is_exact(value: f64, weight: f64) -> bool {
    let before = apply_limit_range(SquashType::Identity, value as f32);
    let after = apply_limit_range(SquashType::Identity, SUPPORT_CONSTANT_BIAS as f32);
    let rescaled = (weight * value) as f32;
    f64::from(after) * f64::from(rescaled) == f64::from(before) * f64::from(weight as f32)
}

/// Whether a target that accumulates `seed + f32(w1) + f32(w2)` — in either
/// order, as the forward pass does from its bias (or `0` for an `IF` role sum) —
/// reads the bit-identical value from one merged edge, `seed + f32(w1 + w2)`
/// (Issue #826).
///
/// The merged weight is rounded once from `f64`, the two separate terms are
/// rounded and added in `f32`, and the seed takes part in the rounding: a pair
/// whose two-term sum is exact can still move the last ulp once the target's
/// bias is added first. An `IF` whose selector cancels, or a discontinuous
/// squash, turns that ulp into another answer. The caller has already required
/// the two edges to be the target's only terms for this key.
fn sum_merge_is_exact(seed: f32, existing: f64, added: f64) -> bool {
    let (e, a) = (existing as f32, added as f32);
    let merged = (seed + (existing + added) as f32).to_bits();
    ((seed + e) + a).to_bits() == merged && ((seed + a) + e).to_bits() == merged
}

/// What the forward pass computes for a neuron with **no** inward synapses.
///
/// This has to mirror [`crate::network::CompiledNetwork::activate`] exactly,
/// and [`apply_squash`] alone does not: the aggregate squashes are handled
/// outside the sum-then-squash path there, and `apply_squash` documents itself
/// as a single-value *fallback* for them, which is not what
/// an empty aggregate produces. Getting this wrong is silent — the creature
/// keeps scoring, just differently — so each aggregate is spelled out:
///
/// | Squash | Empty-input activation | Why |
/// |---|---|---|
/// | `MINIMUM` / `MAXIMUM` | `bias` | no terms, so the extreme falls back to the bias |
/// | `IF` | `bias` | the condition sum is `0`, so the empty negative branch is taken |
/// | anything else | `squash(bias)` | the ordinary weighted-sum path with a sum of zero |
///
/// The result goes through [`apply_limit_range`] because the forward pass does.
/// That clamp is a no-op for every bias [`check_references`] admits —
/// `apply_squash` already bounds its own outputs, and a finite bias is in range
/// for each aggregate arm above — so it is here to keep the mirror complete
/// rather than because a test can tell it apart.
///
/// Crate-visible because [`crate::prune_neuron`] needs the same value to fold a
/// structurally constant neuron into its targets (Issue #590): one mirror of
/// the forward pass, not two.
pub(crate) fn zero_inward_activation(squash: SquashType, bias: f64) -> f32 {
    let bias = bias as f32;
    let raw = match squash {
        SquashType::Minimum | SquashType::Maximum | SquashType::If => bias,
        _ => apply_squash(squash, bias),
    };
    apply_limit_range(squash, raw)
}

/// The activation `uuid` produces on **every** record, when the creature alone
/// proves there is one.
///
/// A constant emits its bias, and a neuron with no inward edge sums nothing —
/// [`zero_inward_activation`] is the shared mirror of the forward pass for that
/// case, and a constant reaches it through the same door. An observation
/// neuron, and any neuron something still feeds, varies with the record and
/// answers `None`.
///
/// This is the **one** home of that question: the `IF` static-condition rewrite
/// here, `prune_neuron`'s structural fold (Issue #590) and `prune_synapse`'s
/// source fold (Issue #591) all ask it here rather than restating it, so they
/// cannot drift apart on what "fixed" means.
///
/// It answers for the neuron alone and ignores listing order. A reader that
/// sits at or before the neuron in a recurrent creature sees it one tick late,
/// so a caller folding the value asks [`fixed_read`] instead, and
/// [`static_condition_branch`] takes both readings (Issue #822).
///
/// # Errors
///
/// Returns [`CleanupError::Creature`] when the neuron declares a squash name
/// this crate does not know.
pub(crate) fn fixed_activation(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<Option<f32>, CleanupError> {
    fixed_activation_from(
        creature,
        uuid,
        || creature.synapses.iter().any(|s| s.to_uuid == uuid),
        || creature.neurons.iter().find(|n| n.uuid == uuid),
    )
}

/// [`fixed_activation`]'s rule, with the two lookups it needs — "does anything
/// feed `uuid`" and "which neuron is `uuid`" — handed in, so a scan of the
/// creature and an [`InwardIndex`] answer the one rule rather than two copies
/// of it. Each lookup runs only when the rule reaches it.
fn fixed_activation_from<'c>(
    creature: &CreatureExport,
    uuid: &str,
    has_inward: impl FnOnce() -> bool,
    neuron: impl FnOnce() -> Option<&'c NeuronExport>,
) -> Result<Option<f32>, CleanupError> {
    // An observation neuron is not listed in `neurons`, and it varies with the
    // record; a name that is neither listed nor an observation is a dangling
    // endpoint `check_references` fails on before any pass runs.
    if is_observation_uuid(creature, uuid) || has_inward() {
        return Ok(None);
    }
    let Some(neuron) = neuron() else {
        return Ok(None);
    };
    Ok(Some(zero_inward_activation(
        squash_of(neuron)?,
        neuron.bias,
    )))
}

/// What a reader sees of `uuid` on every record, when the creature alone
/// proves there is one: [`fixed_activation`], adjusted for a delayed read.
///
/// `read_late` says the reader reaches `uuid` through a back edge, which the
/// forward pass serves one tick late (`0` on a fresh or reset network, the
/// previous record's value afterwards). A non-zero fixed value is therefore not
/// what that reader sees on every record, and answers `None`. A fixed `0.0` is
/// the same a tick late, so it still stands - the reasoning
/// `fold_zero_inward_hidden` already uses (Issue #822).
///
/// # Errors
///
/// Returns [`CleanupError::Creature`] when the neuron declares a squash name
/// this crate does not know.
pub(crate) fn fixed_read(
    creature: &CreatureExport,
    uuid: &str,
    read_late: bool,
) -> Result<Option<f32>, CleanupError> {
    Ok(fixed_activation(creature, uuid)?.filter(|value| !read_late || *value == 0.0))
}

/// Reject what cleanup cannot repair exactly, before any pass runs.
///
/// These are defects in the creature as supplied — an edge naming a neuron
/// that never existed, a value that is not a number — not wreckage a
/// removal left behind, so they fail loudly instead of being papered over.
///
/// [`cleanup_creature_with`] runs it on the creature it is given, and
/// [`crate::flatten_corpus_decided_ifs`] runs it on the creature *before* its
/// flatten, so a defect on an edge the flatten would drop is refused rather
/// than silently repaired (Issue #898).
pub(crate) fn check_references(creature: &CreatureExport) -> Result<(), CleanupError> {
    check_references_with(creature, true)
}

// Repair helpers permit intermediate activation/target shapes, but never leave
// references to absent neurons. Keep endpoint policy shared with strict cleanup.
fn check_references_with(creature: &CreatureExport, strict: bool) -> Result<(), CleanupError> {
    let mut known: HashSet<String> = (0..creature.input).map(input_wire_uuid).collect();
    let inputs = known.clone();
    let mut constants: HashSet<String> = HashSet::new();

    for neuron in &creature.neurons {
        let kind = kind_of(neuron)?;
        if strict {
            squash_of(neuron)?;
        }
        if strict && !neuron.bias.is_finite() {
            return Err(CleanupError::NonFiniteBias {
                uuid: neuron.uuid.clone(),
            });
        }
        if !known.insert(neuron.uuid.clone()) {
            return Err(CleanupError::DuplicateUuid {
                uuid: neuron.uuid.clone(),
            });
        }
        if kind == Kind::Constant {
            constants.insert(neuron.uuid.clone());
        }
    }

    for synapse in &creature.synapses {
        for uuid in [&synapse.from_uuid, &synapse.to_uuid] {
            if !known.contains(uuid) {
                return Err(CleanupError::UnknownEndpoint { uuid: uuid.clone() });
            }
        }
        if strict && inputs.contains(&synapse.to_uuid) {
            return Err(CleanupError::SynapseTargetsInput {
                uuid: synapse.to_uuid.clone(),
            });
        }
        if strict && constants.contains(&synapse.to_uuid) {
            return Err(CleanupError::ConstantHasInward {
                uuid: synapse.to_uuid.clone(),
            });
        }
        if strict && !synapse.weight.is_finite() {
            return Err(CleanupError::NonFiniteWeight {
                from_uuid: synapse.from_uuid.clone(),
                to_uuid: synapse.to_uuid.clone(),
                weight: synapse.weight,
            });
        }
    }
    Ok(())
}

/// Turn the statically-decided `IF` `uuid` into the `IDENTITY` sum of the
/// `branch` it takes, and return the edges that went.
///
/// The taken branch's edges lose their role and become ordinary additive edges
/// (the neuron's bias is kept); the condition edges and the untaken branch's
/// edges are dropped. This is the **one** home of that rewrite: the cleanup's
/// `IF` pass and [`crate::compact_if_collapse::collapse_constant_if`] both call
/// it, so neither may restate which edges survive.
pub(crate) fn flatten_static_if(
    creature: &mut CreatureExport,
    uuid: &str,
    branch: SynapseType,
) -> Vec<SynapseKey> {
    flatten_static_if_with_tags(creature, uuid, branch, None)
}

pub(crate) fn flatten_static_if_with_tags(
    creature: &mut CreatureExport,
    uuid: &str,
    branch: SynapseType,
    tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> Vec<SynapseKey> {
    for neuron in &mut creature.neurons {
        if neuron.uuid == uuid {
            neuron.squash = Some(squash_name_from(SquashType::Identity).to_string());
        }
    }
    let inward: Vec<usize> = creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, s)| s.to_uuid == uuid)
        .map(|(row, _)| row)
        .collect();
    let removed = flatten_branch_edges(&mut creature.synapses, &inward, branch, tags);
    let rows: Vec<usize> = removed.iter().map(|(row, _)| *row).collect();
    remove_rows(&mut creature.synapses, &rows);
    removed.into_iter().map(|(_, key)| key).collect()
}

/// Which of one `IF`'s inward edges a flatten to `branch` keeps — the rule
/// [`flatten_static_if_with_tags`] states, and the one place it is stated.
///
/// `inward` is the rows of `synapses` reaching the `IF`, ascending. The taken
/// branch's edges lose their role in place (their tags follow, in storage
/// order); the rest are answered as `(row, key)`, in storage order, and left
/// where they are, so the caller removes them ([`remove_rows`]) — at once, or,
/// in the cleanup's `IF` pass, once for every flatten the pass makes.
fn flatten_branch_edges(
    synapses: &mut [SynapseExport],
    inward: &[usize],
    branch: SynapseType,
    mut tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> Vec<(usize, SynapseKey)> {
    let mut removed = Vec::new();
    for &row in inward {
        let synapse = &mut synapses[row];
        let role = role_of(synapse);
        let survives = match branch {
            SynapseType::Negative => role == SynapseType::Negative,
            _ => matches!(role, SynapseType::Positive | SynapseType::Standard),
        };
        if survives {
            let original = tags.as_ref().map(|_| synapse.clone());
            synapse.synapse_type = None;
            if let (Some(tags), Some(original)) = (tags.as_deref_mut(), original.as_ref()) {
                tags.normalise_synapse_role(original, synapse);
            }
        } else {
            removed.push((
                row,
                SynapseKey {
                    from_uuid: synapse.from_uuid.clone(),
                    to_uuid: synapse.to_uuid.clone(),
                    role,
                },
            ));
        }
    }
    removed
}

/// Remove `rows` (ascending, distinct) from `synapses`, keeping the order of
/// the rest.
fn remove_rows(synapses: &mut Vec<SynapseExport>, rows: &[usize]) {
    if rows.is_empty() {
        return;
    }
    let mut gone = rows.iter().copied().peekable();
    let mut row = 0usize;
    synapses.retain(|_| {
        let remove = gone.next_if_eq(&row).is_some();
        row += 1;
        !remove
    });
    assert!(
        gone.next().is_none(),
        "remove_rows was handed a row past the end, or rows out of order"
    );
}

/// The `f32` condition selector of the `IF` `uuid`: the sum of
/// `activation * weight as f32` over its condition edges, in storage order.
///
/// `activation` is handed each condition edge and answers what its source
/// emits as that edge reads it, `None` when it varies (the whole question is
/// then `None`). The cleanup asks [`fixed_activation`], reading a back edge
/// both ways ([`static_condition_branch`]); the compaction collapse asks the
/// compiled forward activations. Everything
/// else - the role reading, the `f32` accumulation and its order - lives here.
pub(crate) fn condition_selector<E>(
    creature: &CreatureExport,
    uuid: &str,
    activation: impl FnMut(&SynapseExport) -> Result<Option<f32>, E>,
) -> Result<Option<f32>, E> {
    condition_selector_over(
        creature.synapses.iter().filter(|s| s.to_uuid == uuid),
        activation,
    )
}

/// [`condition_selector`] over `inward`, the edges into one `IF` in storage
/// order — every synapse filtered by target, or an [`InwardIndex`]'s rows.
fn condition_selector_over<'s, E>(
    inward: impl Iterator<Item = &'s SynapseExport>,
    mut activation: impl FnMut(&SynapseExport) -> Result<Option<f32>, E>,
) -> Result<Option<f32>, E> {
    let mut sum = 0.0f32;
    for synapse in inward.filter(|s| role_of(s) == SynapseType::Condition) {
        let Some(value) = activation(synapse)? else {
            return Ok(None);
        };
        sum += value * synapse.weight as f32;
    }
    Ok(Some(sum))
}

/// The branch a selector takes: `> 0` is the positive arm, anything else
/// (zero, negative, `NaN`) the negative one, as the forward pass decides it.
pub(crate) fn branch_of_selector(selector: f32) -> SynapseType {
    if selector > 0.0 {
        SynapseType::Positive
    } else {
        SynapseType::Negative
    }
}

/// The branch an `IF` always takes, when the creature alone decides it.
///
/// `None` means at least one condition source varies with the record, so the
/// branch is genuinely dynamic and no rewrite may assume one.
///
/// A fixed source read through a back edge (listed at or after the `IF`) is
/// read a tick late: `0` on a fresh or reset tick, its fixed value on every
/// tick after. The selector is therefore taken both ways, and the branch is
/// decided only when the two readings pick the **same** arm - a fixed `0.0`
/// always does, and so does a non-zero value on the arm `0` already picks
/// (Issue #822). Where they pick different arms, the `IF` genuinely branches
/// on the tick, so the answer is `None`.
///
/// `> 0` chooses the positive arm, and an untyped edge belongs to it: both
/// readings are [`crate::network::CompiledNetwork::activate`]'s, restated here
/// because that helper reasons over a compiled synapse range and this pass has
/// only the exported creature.
///
/// This is the **one** home of that question. The `IF` rewrite here asks it of
/// the creature it is repairing, and [`crate::prune_neuron`] asks it of the
/// creature the caller handed in — the two readings are what prove a flatten
/// left the branch where it was — so neither may restate the rule.
///
/// The sum is accumulated in `f32`, walking the creature's synapse list in
/// storage order, because that is the closest available mirror of what
/// [`crate::network::CompiledNetwork::activate`] computes for **this**
/// creature: `compile_creature` groups the inward edges of a target in the
/// order it meets them, and a condition edge only ever lands in the condition
/// accumulator. The creature in hand is the one whose behaviour the rewrite
/// must preserve, so mirroring its own storage order — not the canonical order
/// a later pass will impose — is what keeps the strict `> 0` branch decision
/// the same on both sides.
///
/// The mirror is a mirror, not the pass itself: `compile_creature` regroups the
/// edges per target, so the two additions can associate differently and a sum
/// within `f32` rounding of `0` is a boundary neither side can claim to settle
/// for the other. Away from that boundary — which is every condition any
/// training run produces — the branch the two pick is the same, and the flatten
/// is exact.
///
/// # Errors
///
/// Returns [`CleanupError::Creature`] when a condition source declares a squash
/// name this crate does not know.
pub(crate) fn static_condition_branch(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<Option<SynapseType>, CleanupError> {
    decide_static_branch(
        &listing_positions(creature),
        || creature.synapses.iter().filter(|s| s.to_uuid == uuid),
        |source| fixed_activation(creature, source),
    )
}

/// [`static_condition_branch`]'s decision, with its lookups handed in:
/// `position` is [`listing_positions`] of the creature, `inward` walks the
/// edges into the `IF` in storage order, and `fixed` is [`fixed_activation`]
/// of a source. A scan of the creature and an [`InwardIndex`] both answer
/// through here, so the cleanup's indexed pass cannot drift from the rule
/// `prune_neuron` and the corpus flatten ask.
fn decide_static_branch<'s, I>(
    position: &HashMap<String, usize>,
    inward: impl Fn() -> I,
    fixed: impl Fn(&str) -> Result<Option<f32>, CleanupError>,
) -> Result<Option<SynapseType>, CleanupError>
where
    I: Iterator<Item = &'s SynapseExport>,
{
    // Later ticks: every fixed source is read at its fixed value, early or
    // late, because a neuron with no inward edge emits it on every tick.
    let settled = condition_selector_over(inward(), |synapse| fixed(&synapse.from_uuid))?;
    // A fresh or reset tick: a back edge still reads the `0` the network
    // started from, so only forward-edge sources are at their fixed value.
    let first_tick = condition_selector_over(inward(), |synapse| {
        if is_forward_edge(position, synapse) {
            fixed(&synapse.from_uuid)
        } else {
            Ok(Some(0.0))
        }
    })?;
    Ok(match (settled, first_tick) {
        (Some(settled), Some(first_tick))
            if branch_of_selector(settled) == branch_of_selector(first_tick) =>
        {
            Some(branch_of_selector(settled))
        }
        _ => None,
    })
}

/// Is this the wire UUID of one of the creature's observation neurons?
///
/// Input neurons are not listed in `neurons` — the declared width is what says
/// they exist (Issue #550) — so the name is the only thing to test.
pub(crate) fn is_observation_uuid(creature: &CreatureExport, uuid: &str) -> bool {
    canonical_input_index(uuid).is_some_and(|index| index < creature.input)
}

/// Is this a value the **forward pass** can carry?
///
/// A creature stores `f64`, but [`crate::network::CompiledNetwork`] computes in
/// `f32`, so a product that overflows `f32` reaches the forward pass as an
/// infinity however finite it looked in the export. The splice's magnitude rule
/// stays count-only — no comparison against the creature's largest weight, and
/// no `growthCost` in the request — but "finite" is asked in the precision the
/// value is actually read in. `NaN` and an `f64` infinity both fail here too:
/// the cast carries them through.
fn representable(value: f64) -> bool {
    (value as f32).is_finite()
}

/// Add one planned edge to `synapses`, merging it into the row already holding
/// its readable key.
///
/// `None` means the merge would not be exact — cleanup's own [`merge_weights`]
/// rule refused it, or the result was not a number — so the splice that planned
/// it must not happen. The caller keeps the neuron instead.
fn plan_edge(
    synapses: &mut Vec<SynapseExport>,
    edge: SynapseExport,
    target_squash: SquashType,
    source_bias: Option<f64>,
) -> Option<()> {
    let wanted = canonical_role(target_squash, role_of(&edge));
    let collision = synapses.iter().position(|s| {
        s.from_uuid == edge.from_uuid
            && s.to_uuid == edge.to_uuid
            && canonical_role(target_squash, role_of(s)) == wanted
    });
    let Some(index) = collision else {
        synapses.push(edge);
        return Some(());
    };
    let merged = merge_weights(
        merge_rule(target_squash),
        synapses[index].weight,
        edge.weight,
        source_bias,
        &edge,
        target_squash,
    )
    .ok()?;
    if !representable(merged) {
        return None;
    }
    synapses[index].weight = merged;
    Some(())
}

/// Combine two edges that share one readable key, or refuse to (including
/// when the merged weight is not finite).
fn merge_weights(
    rule: MergeRule,
    existing: f64,
    added: f64,
    source_bias: Option<f64>,
    synapse: &SynapseExport,
    target_squash: SquashType,
) -> Result<f64, CleanupError> {
    let inexact = || CleanupError::InexactMerge {
        from_uuid: synapse.from_uuid.clone(),
        to_uuid: synapse.to_uuid.clone(),
        squash: squash_name_from(target_squash),
    };
    let merged = match rule {
        MergeRule::Sum => existing + added,
        // Exact only for a constant source of bias `b`: both terms are then
        // `b · w` on every record, and `b · w` is monotone in `w`, so the
        // extreme term belongs to the extreme weight — the smaller one for
        // `b >= 0` at a `MINIMUM` and the larger one for `b < 0`, mirrored at a
        // `MAXIMUM`. At bias 1 this is the plain extreme of the two weights.
        MergeRule::MinWeight => match source_bias {
            Some(bias) if bias >= 0.0 => existing.min(added),
            Some(_) => existing.max(added),
            None => return Err(inexact()),
        },
        MergeRule::MaxWeight => match source_bias {
            Some(bias) if bias >= 0.0 => existing.max(added),
            Some(_) => existing.min(added),
            None => return Err(inexact()),
        },
    };
    // Issue #908: a merge that cancels to an exact-zero weight must not be
    // manufactured; the splice keeps the two separate edges instead.
    if merged == 0.0 {
        return Err(inexact());
    }
    // A sum past `f64::MAX` overflows to infinity; refuse rather than write it.
    if !merged.is_finite() {
        return Err(CleanupError::NonFiniteWeight {
            from_uuid: synapse.from_uuid.clone(),
            to_uuid: synapse.to_uuid.clone(),
            weight: merged,
        });
    }
    Ok(merged)
}

#[cfg(test)]
mod if_repair_index_tests;
