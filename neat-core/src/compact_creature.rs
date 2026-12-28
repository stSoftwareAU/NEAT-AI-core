//! The one canonical compaction entry point (Issue #779).
//!
//! [`compact_creature`] composes the compaction primitives this crate already
//! owns, in the order the frozen NEAT-AI `buildSafeCompact`
//! (`src/compact/CompactCreature.ts`, revision [`COMPACT_SOURCE_REVISION`])
//! runs them. It adds no rule of its own: every rewrite is a call to a
//! primitive, and this module decides only the order, the bookkeeping (steps,
//! outcome, provenance) and the mode-level contract.
//!
//! # Mode to TypeScript mapping
//!
//! | [`CompactMode`] | TypeScript |
//! |---|---|
//! | `Safe` | `buildSafeCompact` |
//! | `Aggressive` | `compactCreatureVariants`: `aggressivePrune` on the safe result, then cleanup; unlike the frozen TypeScript, the prune also runs when the safe pass changed nothing (Issue #895) |
//! | `PostPrune` | the cleanup tail of `buildSafeCompact` (step 10), run alone |
//! | `TraceDependent` | `compactUnused`: [`choose_unused_neuron`] over the caller's traces and visit order, then [`remove_neuron`](crate::compact_unity_constant::remove_neuron) |
//!
//! # Rule order
//!
//! | TypeScript step | Here |
//! |---|---|
//! | 1. at most one COMPLEMENT bypass per call, repeated within a pass | [`bypass_complement`](crate::compact_complement_bypass::bypass_complement) |
//! | 2. IDENTITY chain fold, one relay per call, repeated within a pass | [`fold_identity_chain`](crate::compact_identity_chain::fold_identity_chain) |
//! | 3. `collapseConstantIf` | [`collapse_constant_if`](crate::compact_if_collapse::collapse_constant_if) |
//! | 4. `foldConstants` | [`fold_constants`](crate::compact_constant_fold::fold_constants) |
//! | 5. `mergeRedundantConstants` | [`merge_redundant_constants`](crate::compact_constant_merge::merge_redundant_constants) |
//! | 6. `mergeParallelBridges` | [`merge_parallel_bridges`](crate::compact_parallel_bridge::merge_parallel_bridges) |
//! | 7. `removeBackwardSynapses` when not in a feedback loop | [`remove_backward_synapses`](crate::compact_backward_synapse::remove_backward_synapses) |
//! | 8. `simplifyLargeWeights` | [`simplify_large_weights`](crate::compact_simplify_large_weights::simplify_large_weights) with optional caller-supplied MCMC |
//! | 9. `pruneZeroWeightSynapses` | [`prune_zero_weight_synapses`](crate::compact_zero_weight::prune_zero_weight_synapses) |
//! | 10. `cleanupOrphanedNeurons` and `pruneDeadSubgraphs` | [`cleanup_creature`](crate::prune_cleanup::cleanup_creature) |
//! | role-typed `IF` or threshold-squash (Issue #820) exactness probe, which discards a pass whose probe outputs move | `exact_behaviour_preserved` after every safe pass of `Safe` and of the safe stage of `Aggressive`, and of the Aggressive continuation, which is judged against the post-prune creature it starts from (Issue #814) |
//!
//! Every safe step of the frozen `buildSafeCompact` is composed here. Steps 2
//! and 7 carry guards stricter than TypeScript (listing order and `IF`
//! reachability for the chain fold; aggregate targets, non-finite weights and
//! the last inbound of an output for the backward removal), each documented on
//! its primitive.
//!
//! # Fixed-point iteration (Issue #894)
//!
//! TypeScript runs the sequence once. A single pass can leave newly exposed
//! simplifications on the table — cleanup folds a hidden neuron into a
//! constant, say, *after* [`collapse_constant_if`](crate::collapse_constant_if) already ran — so the safe
//! sequence and the cleanup stage each repeat until a pass records no content
//! change. Every content-changing pass removes structure or rewrites
//! parameters, so a creature still making progress settles long before the bound; each loop's
//! pass cap is derived from the size of the creature entering it
//! (`8 + 4 · (neurons + synapses)`, the cleanup engine's own shape), so only a
//! rewrite cycle reaches it, and that fails as [`CleanupError::NotStable`]
//! instead of looping. Steps 1 and 2 rewrite at most one neuron per call, so
//! each repeats *within* a pass until it reports no change: a creature holding
//! K independent COMPLEMENT bypasses or identity relays settles in one changing
//! pass, not K, so the pass count does not grow with them. Only the first pass of a call draws MCMC acceptances. The aggressive
//! mode revisits the safe sequence again after its prune, and the report's
//! [`CompactReport::passes`] counts the passes run.
//!
//! The Issue #814 exactness probe judges every pass against the call's input
//! (the post-prune creature for the `Aggressive` continuation) and discards a
//! pass that moves the probe outputs. Arming is decided from the creature each
//! call receives, and the continuation stays armed when the input armed it, so
//! it is never left unprobed because the safe stage removed the structure that
//! armed the probe. A *further* call on a
//! result whose accepted passes removed every role-typed `IF` and
//! discontinuous neuron is unarmed, so that result is not guaranteed to be a
//! fixed point across calls.
//!
//! # Trace-dependent mode and deadlines
//!
//! [`CompactMode::TraceDependent`] runs `compactUnused`'s choice and removal as
//! one recorded [`CompactRule::UnusedNeuronRemoval`] step. The caller supplies
//! what TypeScript drew from the run: the traced statistics, the shuffled visit
//! order, the unity slots held by tags, the UUID a new unity constant takes, and
//! the reconnect draws. No safe rule runs in this mode, as in TypeScript.
//!
//! [`compact_creature_until`] takes a caller-supplied `expired` check, consulted
//! before every rule. Once it answers `true` the pass stops with
//! [`CompactError::DeadlineExceeded`] and returns no creature, so a caller keeps
//! its original. The check is a closure rather than an `Instant`, because
//! `Instant::now` panics on `wasm32-unknown-unknown`.
//!
//! # What the caller keeps
//!
//! Scoring and selection between the safe and aggressive results, tags,
//! collecting the traces and drawing the shuffle, and the clock behind a
//! deadline all stay with the host.
//!
//! # Outcome and memetic data
//!
//! A pass that records no step is [`CompactOutcome::NoOp`] and returns the
//! input unchanged, memetic record included. The exactness probe (Issue #814)
//! judges each safe pass against its reference creature (the input, or for the
//! Aggressive continuation the post-prune creature it starts from) and discards a pass whose probe
//! outputs move, ending the loop. A rejected first pass leaves no step, so it
//! is also a `NoOp`; `Aggressive` still prunes that unchanged result (Issue #895, a
//! deliberate departure from the frozen TypeScript) and is `NoOp` only when the
//! prune removes nothing either; a rejected later pass leaves the earlier passes' result, which is `Changed`.
//! A pass that records a step is [`CompactOutcome::Changed`]: in `Safe` and
//! `Aggressive` the memetic record is dropped, because every rewrite
//! invalidates the values tuned for the old creature, as TypeScript's
//! `delete memetic` does. `forward_only` is kept when the input carried it.
//! `PostPrune` leaves the memetic record to cleanup, whose own contract
//! governs it.

use std::collections::HashSet;
use std::fmt;

use crate::compact_aggressive_prune::{AggressivePruneError, aggressive_prune};
use crate::compact_backward_synapse::remove_backward_synapses_unchecked;
use crate::compact_behaviour_guard::{
    exact_behaviour_preserved, has_discontinuous_squash, has_role_typed_if_structure,
};
use crate::compact_complement_bypass::bypass_complement_with_tags_unchecked;
use crate::compact_constant_fold::fold_constants_with_tags_unchecked;
use crate::compact_constant_merge::merge_redundant_constants_with_tags_unchecked;
use crate::compact_dead_subgraphs::{
    prune_dead_subgraphs_validated, prune_dead_subgraphs_validated_owned,
};
use crate::compact_identity_chain::fold_identity_chain_with_tags_unchecked;
use crate::compact_if_collapse::collapse_constant_if_with_tags_unchecked;
use crate::compact_parallel_bridge::{
    ParallelBridgeMergeError, merge_parallel_bridges_with_tags_unchecked,
};
use crate::compact_simplify_large_weights::{McmcAcceptance, simplify_large_weights_unchecked};
use crate::compact_tags::CompactionTags;
use crate::compact_unity_constant::{NeuronRemovalError, UnitySlot, remove_neuron_unchecked};
use crate::compact_unused_choice::{
    UnusedChoiceError, UnusedNeuronCandidate, choose_unused_neuron,
};
use crate::compact_zero_weight::{
    NarrowZeroWeightOptions, prune_zero_weight_synapses_with_unchecked,
};
use crate::creature::{
    CreatureError, CreatureExport, MemeticExport, NeuronExport, SynapseExport, parse_synapse_type,
    validate_creature_width,
};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology, has_frozen};
use crate::prune_cleanup::{
    CleanupError, CleanupOptions, SynapseKey, cleanup_creature_with_tags_unchecked,
};

/// The NEAT-AI revision whose `buildSafeCompact` and aggressive pass this
/// module mirrors.
pub const COMPACT_SOURCE_REVISION: &str = "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab";

/// Which compaction pass to run.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactMode {
    /// The safe pipeline: every exact rule this crate ports, then cleanup.
    Safe,
    /// The safe pipeline, then speculative low-weight pruning and cleanup.
    ///
    /// The prune runs even when the safe pass changed nothing (Issue #895); the
    /// result is `NoOp` only when neither stage changed anything. A `frozen_synapses` key
    /// names the edges the pruning must keep, by `(from, to, role)`. A key that
    /// the safe pass already removed matches nothing and is ignored.
    Aggressive {
        /// Edges with `|weight|` below this are candidates. `NaN` is refused.
        weight_threshold: f64,
        /// Edges the pruning must never remove.
        frozen_synapses: Vec<SynapseKey>,
    },
    /// Cleanup alone, for a creature some other pass already pruned.
    PostPrune,
    /// `compactUnused`: choose one traced hidden neuron and remove it.
    TraceDependent(TraceDependentPass),
}

/// The caller's inputs to [`CompactMode::TraceDependent`].
///
/// Everything TypeScript's `compactUnused` drew from the run is passed in, so
/// the pass is deterministic.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceDependentPass {
    /// One entry per `creature.neurons` entry, in the same order. See
    /// [`choose_unused_neuron`].
    pub candidates: Vec<UnusedNeuronCandidate>,
    /// The visit order, a permutation of `0..creature.neurons.len()`.
    pub shuffled: Vec<usize>,
    /// The plank constant the effect subtracts per inbound synapse.
    pub plank_constant: f64,
    /// The constants a `compact-unity-slot` tag marks. See [`remove_neuron`](crate::compact_unity_constant::remove_neuron).
    pub unity_slots: Vec<UnitySlot>,
    /// The UUID a unity constant takes if the removal has to add one.
    pub unity_uuid: String,
    /// The uniform reconnect draws in `[0, 1)`.
    ///
    /// Issue #908: accepted for ABI parity with the frozen TypeScript
    /// callers, but never consumed — the zero-weight reconnect is gone, and
    /// stranded hidden targets become constants instead.
    pub reconnect_draws: Vec<f64>,
}

/// Options for one [`compact_creature`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactOptions {
    /// Which pass to run.
    pub mode: CompactMode,
    /// The caller's training flag. The COMPLEMENT bypass reads it in its
    /// forward-only guard; the backward-synapse removal runs only when it is
    /// `false` (which declares stateless activation).
    pub feedback_loop: bool,
}

impl Default for CompactOptions {
    fn default() -> Self {
        Self {
            mode: CompactMode::Safe,
            feedback_loop: false,
        }
    }
}

/// One rule that changed the creature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactRule {
    /// [`bypass_complement`](crate::compact_complement_bypass::bypass_complement).
    ComplementBypass,
    /// [`fold_identity_chain`](crate::compact_identity_chain::fold_identity_chain).
    IdentityChainFold,
    /// [`collapse_constant_if`](crate::compact_if_collapse::collapse_constant_if).
    ConstantIfCollapse,
    /// [`fold_constants`](crate::compact_constant_fold::fold_constants).
    ConstantFold,
    /// [`merge_redundant_constants`](crate::compact_constant_merge::merge_redundant_constants).
    ConstantMerge,
    /// [`merge_parallel_bridges`](crate::compact_parallel_bridge::merge_parallel_bridges).
    ParallelBridgeMerge,
    /// [`remove_backward_synapses`](crate::compact_backward_synapse::remove_backward_synapses).
    BackwardSynapseRemoval,
    /// [`simplify_large_weights`](crate::compact_simplify_large_weights::simplify_large_weights).
    SimplifyLargeWeights,
    /// [`prune_zero_weight_synapses`](crate::compact_zero_weight::prune_zero_weight_synapses).
    ZeroWeightPrune,
    /// [`aggressive_prune`].
    AggressivePrune,
    /// [`cleanup_creature`](crate::prune_cleanup::cleanup_creature).
    Cleanup,
    /// [`choose_unused_neuron`] then [`remove_neuron`](crate::compact_unity_constant::remove_neuron).
    UnusedNeuronRemoval,
}

impl CompactRule {
    /// The camelCase name this rule carries on the wire.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::ComplementBypass => "complementBypass",
            Self::IdentityChainFold => "identityChainFold",
            Self::ConstantIfCollapse => "constantIfCollapse",
            Self::ConstantFold => "constantFold",
            Self::ConstantMerge => "constantMerge",
            Self::ParallelBridgeMerge => "parallelBridgeMerge",
            Self::BackwardSynapseRemoval => "backwardSynapseRemoval",
            Self::SimplifyLargeWeights => "simplifyLargeWeights",
            Self::ZeroWeightPrune => "zeroWeightPrune",
            Self::AggressivePrune => "aggressivePrune",
            Self::Cleanup => "cleanup",
            Self::UnusedNeuronRemoval => "unusedNeuronRemoval",
        }
    }
}

/// One recorded rule application.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactStep {
    /// The rule that changed the creature.
    pub rule: CompactRule,
    /// Neuron UUIDs present before the step and absent after it, in input order.
    pub removed_neurons: Vec<String>,
    /// Synapse count before the step.
    pub synapses_before: usize,
    /// Synapse count after the step.
    pub synapses_after: usize,
    /// Neurons rescaled by the step. Non-zero only for
    /// [`CompactRule::SimplifyLargeWeights`].
    pub rescaled_neurons: usize,
}

/// Whether the pass changed the creature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactOutcome {
    /// At least one step was recorded.
    Changed,
    /// No step was recorded, and the creature is the input unchanged.
    NoOp,
}

/// Where a report came from, so a stored creature can be traced to its source.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactProvenance {
    /// This crate's version, `CARGO_PKG_VERSION`.
    pub crate_version: &'static str,
    /// The NEAT-AI revision the rules mirror, [`COMPACT_SOURCE_REVISION`].
    pub source_revision: &'static str,
    /// `"safe"`, `"aggressive"`, `"postPrune"` or `"traceDependent"`.
    pub mode: &'static str,
}

/// The result of one [`compact_creature`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactReport {
    /// The compacted creature, or a clone of the input on a no-op.
    pub creature: CreatureExport,
    /// Whether anything changed.
    pub outcome: CompactOutcome,
    /// Every rule that changed the creature, in application order.
    pub steps: Vec<CompactStep>,
    /// Passes of the pipeline sequence run before stability (Issue #894).
    ///
    /// The safe pipeline and the cleanup stage each iterate until a pass
    /// records no content change, so newly exposed simplifications are
    /// revisited. Counts the passes actually run: `1` when the first pass
    /// changes nothing, larger when a later pass folded something an earlier
    /// rule exposed. A pass the Issue #814 exactness probe rejects is counted
    /// too, and ends the loop: a rejected first pass is a
    /// [`CompactOutcome::NoOp`] with `passes == 1`, and a rejected later pass
    /// leaves a [`CompactOutcome::Changed`] result holding the earlier passes'
    /// steps, with `passes` the passes run including the rejected one.
    ///
    /// The probe is armed per call from the creature that call receives, so a
    /// result whose later pass was rejected is not guaranteed to be a fixed
    /// point for a further call: when the accepted passes removed every
    /// role-typed `IF` and discontinuous neuron, the further call is unarmed
    /// and applies the rejected rewrite.
    pub passes: usize,
    /// Input neurons that are not outputs, the TypeScript `old-neurons` count.
    pub old_neurons: usize,
    /// Crate version, source revision and mode.
    pub provenance: CompactProvenance,
    /// The unity constant a [`CompactMode::TraceDependent`] removal added, so
    /// the caller can write its `compact-unity-slot` tag back. `None` in every
    /// other mode.
    pub unity_constant: Option<UnitySlot>,
}

/// Why [`compact_creature`] refused to run.
///
/// [`CleanupError`] and [`CreatureError`] derive only `Debug`, so this does too.
#[derive(Debug)]
pub enum CompactError {
    /// The creature broke the observation-width contract.
    Creature(CreatureError),
    /// A parallel-bridge merge would have produced a non-finite number.
    ParallelBridge(ParallelBridgeMergeError),
    /// The aggressive pass refused its threshold.
    Aggressive(AggressivePruneError),
    /// Cleanup refused the creature, so no creature was returned.
    Cleanup(CleanupError),
    /// The finished compaction would have broken the frozen-topology contract
    /// (Issue #964). No creature is returned and the caller's tags are left
    /// unchanged. Each rewrite that would break the contract is narrowed or
    /// skipped before this point, so this is a backstop.
    FrozenTopology(FrozenTopologyError),
    /// The trace-dependent choice refused its candidates or visit order.
    UnusedChoice(UnusedChoiceError),
    /// The trace-dependent removal refused the chosen neuron or its slots.
    NeuronRemoval(NeuronRemovalError),
    /// The caller's deadline expired before the pass finished. No creature is
    /// returned.
    DeadlineExceeded {
        /// The steps recorded before the deadline was seen.
        steps_completed: usize,
    },
}

impl fmt::Display for CompactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Creature(e) => e.fmt(f),
            Self::ParallelBridge(e) => e.fmt(f),
            Self::Aggressive(e) => e.fmt(f),
            Self::Cleanup(e) => e.fmt(f),
            Self::FrozenTopology(e) => e.fmt(f),
            Self::UnusedChoice(e) => e.fmt(f),
            Self::NeuronRemoval(e) => e.fmt(f),
            Self::DeadlineExceeded { steps_completed } => write!(
                f,
                "The compaction deadline expired after {steps_completed} steps"
            ),
        }
    }
}

impl std::error::Error for CompactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Creature(e) => Some(e),
            Self::ParallelBridge(e) => Some(e),
            Self::Aggressive(e) => Some(e),
            Self::Cleanup(e) => Some(e),
            Self::FrozenTopology(e) => Some(e),
            Self::UnusedChoice(e) => Some(e),
            Self::NeuronRemoval(e) => Some(e),
            Self::DeadlineExceeded { .. } => None,
        }
    }
}

/// Compact a creature with the canonical pipeline for `options.mode`.
///
/// The input is never modified. The width contract is checked first, and an
/// aggressive `NaN` threshold is refused before any rule runs.
///
/// # Errors
///
/// [`CompactError::Creature`] for a bad width, [`CompactError::Aggressive`] for
/// a `NaN` threshold, [`CompactError::ParallelBridge`] for a non-finite merge,
/// [`CompactError::Cleanup`] when cleanup refuses the creature, and
/// [`CompactError::FrozenTopology`] if a result would break the frozen-topology
/// contract. Frozen marks on the input are honoured (Issue #964): each rewrite
/// that would break [`check_frozen_topology`] is narrowed or skipped, and the
/// other rewrites in the pass still run.
///
/// # Examples
///
/// ```
/// use neat_core::{CompactMode, CompactOptions, CompactOutcome, CompactRule, CreatureExport, NeuronExport, SynapseExport, compact_creature};
///
/// // `h` is a COMPLEMENT neuron feeding the output; the bypass removes it.
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![
///         NeuronExport { id: None, neuron_type: "hidden".into(), uuid: "h".into(), bias: 0.0, squash: Some("COMPLEMENT".into()), tags: None, frozen: None },
///         NeuronExport { id: None, neuron_type: "output".into(), uuid: "output-0".into(), bias: 0.0, squash: Some("IDENTITY".into()), tags: None, frozen: None },
///     ],
///     synapses: vec![
///         SynapseExport { from_uuid: "input-0".into(), to_uuid: "h".into(), weight: 1.0, synapse_type: None, frozen: None },
///         SynapseExport { from_uuid: "h".into(), to_uuid: "output-0".into(), weight: 1.0, synapse_type: None, frozen: None },
///     ],
///     semantic_version: None,
///     forward_only: false,
///     memetic: None,
/// };
/// let report = compact_creature(&creature, &CompactOptions::default()).unwrap();
/// assert_eq!(report.outcome, CompactOutcome::Changed);
/// assert_eq!(report.steps[0].rule, CompactRule::ComplementBypass);
/// assert_eq!(report.creature.neurons.len(), 1);
/// ```
pub fn compact_creature(
    creature: &CreatureExport,
    options: &CompactOptions,
) -> Result<CompactReport, CompactError> {
    compact_creature_until(creature, options, || false)
}

/// [`compact_creature`] with a deadline.
///
/// `expired` is consulted before every rule. When it answers `true`, the pass
/// stops and no creature is returned. A pass whose deadline never expires is
/// identical to [`compact_creature`].
///
/// # Errors
///
/// Every [`compact_creature`] error, and [`CompactError::DeadlineExceeded`]
/// when `expired` answers `true`.
///
/// # Examples
///
/// ```
/// use neat_core::{CompactError, CompactOptions, CreatureExport, NeuronExport, compact_creature_until};
///
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![NeuronExport { id: None, neuron_type: "output".into(), uuid: "output-0".into(), bias: 0.0, squash: Some("IDENTITY".into()), tags: None, frozen: None }],
///     synapses: vec![],
///     semantic_version: None,
///     forward_only: false,
///     memetic: None,
/// };
/// let expired = compact_creature_until(&creature, &CompactOptions::default(), || true);
/// assert!(matches!(expired, Err(CompactError::DeadlineExceeded { steps_completed: 0 })));
/// ```
pub fn compact_creature_until(
    creature: &CreatureExport,
    options: &CompactOptions,
    expired: impl FnMut() -> bool,
) -> Result<CompactReport, CompactError> {
    compact_creature_with_mcmc_until(creature, options, None, expired)
}

/// Canonical compaction with the legacy probabilistic large-weight acceptance.
///
/// Only the safe pipeline (including the safe stage of aggressive mode) reads
/// `mcmc`. Other modes do not rescale weights or consume draws. Random draws are
/// supplied lazily by the caller, exactly as in [`simplify_large_weights`](crate::compact_simplify_large_weights::simplify_large_weights).
/// The ordinary entry points remain greedy and retain their existing signatures.
///
/// # Errors
///
/// The same errors as [`compact_creature_until`].
pub fn compact_creature_with_mcmc_until(
    creature: &CreatureExport,
    options: &CompactOptions,
    mcmc: Option<McmcAcceptance<'_>>,
    expired: impl FnMut() -> bool,
) -> Result<CompactReport, CompactError> {
    compact_creature_with_tags_until(
        creature,
        options,
        mcmc,
        &mut CompactionTags::default(),
        expired,
    )
}

/// Canonical compaction with transactional neuron/synapse tag metadata.
///
/// Rewrite owners transfer tags while editing edges. A refusal, expired deadline
/// or a first-pass exactness rejection (a `NoOp`) leaves both input and caller
/// metadata unchanged. A later pass the exactness probe rejects has its tag
/// transfers rolled back, and the earlier passes' `Changed` result is committed
/// with their tags.
///
/// Frozen marks on the creature's neurons and synapses are merged with the
/// caller's frozen tag sets into one contract (Issue #964): each rewrite that
/// would break [`check_frozen_topology`] is narrowed or skipped, the other
/// rewrites in the pass still run, and the marks are written back onto a
/// changed result. [`CompactError::FrozenTopology`] is the backstop when a
/// finished result still breaks the contract.
///
/// # Errors
/// The same errors as [`compact_creature_until`], including
/// [`CompactError::FrozenTopology`] when a result would break the contract; the
/// caller's tags are then left unchanged.
pub fn compact_creature_with_tags_until(
    creature: &CreatureExport,
    options: &CompactOptions,
    mcmc: Option<McmcAcceptance<'_>>,
    tags: &mut CompactionTags,
    expired: impl FnMut() -> bool,
) -> Result<CompactReport, CompactError> {
    let original = creature;
    let working = original.without_memetic_history();
    let creature = working.as_ref();
    let mut candidate_tags = tags.clone();
    candidate_tags.absorb_frozen_marks(creature);
    let marked = marked_reference(creature, &candidate_tags);
    let mut report = compact_pipeline(creature, options, mcmc, &mut candidate_tags, expired)?;
    if report.outcome == CompactOutcome::Changed {
        if let Some(marked) = &marked {
            candidate_tags.apply_frozen_marks(&mut report.creature);
            check_frozen_topology(marked, &report.creature)
                .map_err(CompactError::FrozenTopology)?;
        }
        candidate_tags.retain_for(&report.creature);
        *tags = candidate_tags;
    }
    report.creature.restore_memetic_history(original);
    Ok(report)
}

/// Safe and aggressive reports sharing one canonical safe pass.
#[derive(Debug)]
pub struct CompactVariants {
    /// The complete safe report, identical to a separate safe call.
    pub safe: CompactReport,
    /// Metadata belonging to the safe candidate.
    pub safe_tags: CompactionTags,
    /// Aggressive continuation, or its refusal without losing the safe result.
    pub aggressive: Result<CompactReport, CompactError>,
    /// Metadata belonging to a successful aggressive candidate.
    pub aggressive_tags: CompactionTags,
}

/// Produce both legacy variants while consuming the safe rules and RNG once.
///
/// The aggressive continuation starts from the same unfinalised safe graph as
/// a separate aggressive call. Each report retains its ordinary provenance and
/// full step history. Input graph and metadata remain unchanged.
///
/// # Errors
/// Refuses invalid width, NaN threshold or a failed safe pass. Aggressive-only
/// errors are returned in the aggressive field so callers can retain safe.
pub fn compact_creature_variants_until(
    creature: &CreatureExport,
    feedback_loop: bool,
    weight_threshold: f64,
    frozen_synapses: &[SynapseKey],
    mcmc: Option<McmcAcceptance<'_>>,
    tags: &CompactionTags,
    mut expired: impl FnMut() -> bool,
) -> Result<CompactVariants, CompactError> {
    let original = creature;
    let working = original.without_memetic_history();
    let creature = working.as_ref();
    validate_creature_width(creature).map_err(CompactError::Creature)?;
    if weight_threshold.is_nan() {
        return Err(CompactError::Aggressive(AggressivePruneError::NanThreshold));
    }
    let clock = &mut Deadline {
        expired: &mut expired,
    };
    let mut safe_tags = tags.clone();
    safe_tags.absorb_frozen_marks(creature);
    let marked = marked_reference(creature, &safe_tags);
    let mut steps = Vec::new();
    let mut safe_passes = 0usize;
    // Issue #894: the safe stage iterates to stability; only its first pass
    // draws, so the call still makes one MCMC proposal round.
    let mut safe = safe_pass_to_stability(
        creature.clone(),
        probe_armed(creature).then_some(creature),
        feedback_loop,
        mcmc,
        &mut safe_tags,
        &mut steps,
        clock,
        &mut safe_passes,
    )?;
    if steps.is_empty() {
        safe_tags = tags.clone();
    } else {
        if let Some(marked) = &marked {
            safe_tags.apply_frozen_marks(&mut safe);
            check_frozen_topology(marked, &safe).map_err(CompactError::FrozenTopology)?;
        }
        safe_tags.retain_for(&safe);
    }
    let mut safe_report = finish_report(
        creature,
        &CompactMode::Safe,
        safe.clone(),
        steps.clone(),
        None,
        safe_passes,
    );
    let mut aggressive_tags = safe_tags.clone();
    aggressive_tags.absorb_frozen_marks(creature);
    let aggressive_mode = CompactMode::Aggressive {
        weight_threshold,
        frozen_synapses: frozen_synapses.to_vec(),
    };
    let mut aggressive_passes = safe_passes;
    // The aggressive continuation keeps its own error channel: any failure —
    // a refused prune or a deadline expiring after the safe stage — lands in
    // the `aggressive` field so callers keep the safe result.
    let safe_recorded = !steps.is_empty();
    let mut aggressive = (|| -> Result<CompactReport, CompactError> {
        // Issue #895: the prune runs even when the safe stage recorded no step.
        let candidate = aggressive_pass(
            safe.clone(),
            weight_threshold,
            frozen_synapses,
            &mut aggressive_tags,
            &mut steps,
            clock,
        )?;
        if !safe_recorded && steps.is_empty() {
            return Ok(finish_report(
                creature,
                &aggressive_mode,
                safe,
                steps,
                None,
                aggressive_passes,
            ));
        }
        // The continuation revisits the safe rules without drawing: the
        // call's single proposal round was the safe stage's first pass.
        // Its reference is the post-prune creature it starts from: a safe
        // rule must not move behaviour relative to the creature it rewrites.
        // Armed by the call's input too: the safe stage may have removed
        // the structure that armed it, and must not be undone here.
        let reference =
            (probe_armed(creature) || probe_armed(&candidate)).then(|| candidate.clone());
        let candidate = safe_pass_to_stability(
            candidate,
            reference.as_ref(),
            feedback_loop,
            None,
            &mut aggressive_tags,
            &mut steps,
            clock,
            &mut aggressive_passes,
        )?;
        Ok(finish_report(
            creature,
            &aggressive_mode,
            candidate,
            steps,
            None,
            aggressive_passes,
        ))
    })()
    .and_then(|mut report| {
        if report.outcome == CompactOutcome::Changed
            && let Some(marked) = &marked
        {
            aggressive_tags.apply_frozen_marks(&mut report.creature);
            check_frozen_topology(marked, &report.creature)
                .map_err(CompactError::FrozenTopology)?;
        }
        Ok(report)
    });
    if let Ok(report) = &aggressive
        && report.outcome == CompactOutcome::Changed
    {
        aggressive_tags.retain_for(&report.creature);
    } else {
        aggressive_tags = safe_tags.clone();
    }
    safe_report.creature.restore_memetic_history(original);
    if let Ok(report) = &mut aggressive {
        report.creature.restore_memetic_history(original);
    }
    Ok(CompactVariants {
        safe: safe_report,
        safe_tags,
        aggressive,
        aggressive_tags,
    })
}

/// Upper bound on the passes of one fixed-point loop (Issue #894).
///
/// Derived from the size of the creature entering the loop, with the same
/// `8 + 4 · (neurons + synapses)` shape as the cleanup engine's own cap
/// (`prune_cleanup.rs`). A content-changing pass either removes structure —
/// at most `neurons + synapses` of those — or only rewrites parameters, so a
/// creature that is still making progress never reaches the bound, however
/// long its relay chain. Only a rewrite cycle (a pass sequence that never
/// settles) does, and that fails loud as [`CleanupError::NotStable`] instead
/// of looping. A fixed constant would instead refuse a legitimate cascade of
/// more passes than the constant: rules 1 and 2 repeat within a pass, but a
/// cascade one rule exposes for another can still settle one pass at a time.
fn fixed_point_pass_cap(creature: &CreatureExport) -> usize {
    8 + 4 * (creature.neurons.len() + creature.synapses.len())
}

/// Repeat `pass` until it records no content change (Issue #894).
///
/// The single home of the fixed-point loop: both the safe sequence and the
/// cleanup stage run through it. Steps recorded by a pass whose content did
/// not move (order-only changes) are dropped, so `steps` always mirrors real
/// rewrites. `pass` receives the zero-based pass index of this loop. Each loop
/// carries its own [`fixed_point_pass_cap`], derived from the creature that
/// enters it, so the Aggressive continuation is bounded independently of the
/// safe stage before it; `passes` accumulates across loops for the report.
fn iterate_to_stability(
    creature: CreatureExport,
    steps: &mut Vec<CompactStep>,
    passes: &mut usize,
    mut pass: impl FnMut(
        CreatureExport,
        usize,
        &mut Vec<CompactStep>,
    ) -> Result<CreatureExport, CompactError>,
) -> Result<CreatureExport, CompactError> {
    let cap = fixed_point_pass_cap(&creature);
    let mut current = creature;
    let mut run = 0usize;
    loop {
        *passes += 1;
        let step_start = steps.len();
        let before = current.clone();
        let next = pass(current, run, steps)?;
        run += 1;
        if same_content(&before, &next) {
            // Stable: this pass changed no content, so any steps it recorded
            // were order-only and are not rewrites.
            steps.truncate(step_start);
            return Ok(next);
        }
        current = next;
        if run >= cap {
            return Err(CompactError::Cleanup(CleanupError::NotStable {
                passes: run,
            }));
        }
    }
}

/// Run the safe sequence (rules plus cleanup) to stability (Issue #894).
///
/// A single pass can leave newly exposed simplifications on the table —
/// cleanup folds a hidden neuron into a constant, say, *after*
/// [`CompactRule::ConstantIfCollapse`] already ran — so the sequence repeats
/// through [`iterate_to_stability`]. The caller's deadline keeps the documented
/// cadence — consulted before every rule, including each pass's first rule.
///
/// **Exactness probe (Issue #814).** The role-typed `IF` and discontinuous
/// squash probe, the last check of `buildSafeCompact`, runs after every pass.
/// `probe` is the **armed** reference creature, or `None` when the probe does
/// not apply; the caller decides arming through [`probe_armed`]. `Safe` and the
/// safe stage of `Aggressive` pass the original input, armed when the input
/// carries a role-typed `IF` structure or a discontinuous squash neuron
/// (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid` or `TAN`, a
/// departure from TypeScript, Issue #820). The Aggressive continuation passes
/// the post-prune creature it starts from (a safe rule must not move behaviour
/// relative to the creature it rewrites; the speculative prune itself is the
/// only inexact step), armed when **either** the call's input or that
/// post-prune creature arms it: the safe stage's accepted passes can remove the
/// very `IF` or discontinuous neuron that armed the probe, and an unarmed
/// continuation would then re-apply the rewrite the safe stage just rejected.
/// A pass that recorded steps and whose result moves the probe outputs relative
/// to `probe` is discarded: its tags and result are restored to the pre-pass
/// state, the loop sees no content change and stops. The last accepted pass's
/// result is returned with its steps, a `NoOp` (the input, no steps) when the
/// first pass is rejected, and the rejected pass is counted in `passes`.
/// Probing per pass, rather than once after the fixed point, keeps an exact
/// first pass from being thrown away with a later pass's rejected rewrite.
/// `PostPrune` does not probe, as in TypeScript. Unarmed, no clones are taken.
///
/// Arming is decided per **call** from the creature that call receives, so the
/// result of a later pass the probe rejected is not necessarily a fixed point
/// for a further call: when the accepted passes removed every `IF` and
/// discontinuous neuron, a fresh call is unarmed and applies the rejected
/// rewrite, exactly as it would for any creature without those structures.
///
/// **MCMC draws.** `mcmc` is handed to the **first** pass only, so a call makes
/// exactly one proposal round of worsening rescales, as before the fixed point:
/// a later pass accepts only strictly improving rescales and never draws, so a
/// worsening rescale rejected in pass 1 is not re-proposed and re-drawn.
#[allow(clippy::too_many_arguments)]
fn safe_pass_to_stability(
    creature: CreatureExport,
    probe: Option<&CreatureExport>,
    feedback_loop: bool,
    mcmc: Option<McmcAcceptance<'_>>,
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
    passes: &mut usize,
) -> Result<CreatureExport, CompactError> {
    let mut mcmc = mcmc;
    iterate_to_stability(creature, steps, passes, |current, _, steps| {
        // Issue #964: the frozen contract is enforced per rewrite inside
        // `safe_pass` (see `frozen_gated`), so a rewrite that would touch
        // frozen structure is skipped without holding back the rest of the
        // pass. Only the exactness probe still judges the pass as a whole.
        let Some(input) = probe else {
            return safe_pass(current, feedback_loop, mcmc.take(), tags, steps, clock);
        };
        let saved_current = current.clone();
        let saved_tags = tags.clone();
        let step_start = steps.len();
        let next = safe_pass(current, feedback_loop, mcmc.take(), tags, steps, clock)?;
        if steps.len() > step_start && !exact_behaviour_preserved(input, &next) {
            // Rejected: hand back the pre-pass state so the loop sees no
            // content change, drops this pass's steps and stops.
            *tags = saved_tags;
            return Ok(saved_current);
        }
        Ok(next)
    })
}

/// A single-rule compaction result that a direct call can decline
/// (Issue #964): the creature it produced, and the "changed nothing" result
/// for an input.
pub(crate) trait DirectRewrite {
    /// The creature the rule produced.
    fn rewritten(&self) -> &CreatureExport;
    /// The result of the rule when it changes nothing on `input`.
    fn unchanged(input: &CreatureExport) -> Self;
}

/// Run a public single-rule compaction primitive under the frozen-topology
/// rule when a host calls it directly (Issue #964).
///
/// With nothing frozen — no struct mark on `creature` and no frozen set in
/// `tags` — `rule` runs exactly as before. Otherwise the struct marks are
/// absorbed into the tags the rule sees (a local set when the caller passed
/// none), so a rule that already skips a frozen candidate goes on to rewrite
/// unrelated structure; and a result that would still break
/// [`check_frozen_topology`] is declined whole — the rule's "changed nothing"
/// result, with the caller's tags restored. The primitives keep their
/// signatures, so the refusal is the unchanged result, as
/// `delete_smooth_synapse` answers `None`. Compaction calls each rule's
/// unchecked form under [`frozen_gated`], which narrows instead.
pub(crate) fn frozen_direct<R: DirectRewrite, E>(
    creature: &CreatureExport,
    tags: Option<&mut CompactionTags>,
    rule: impl FnOnce(Option<&mut CompactionTags>) -> Result<R, E>,
) -> Result<R, E> {
    let tags_freeze = tags
        .as_deref()
        .is_some_and(|t| !t.frozen_neurons.is_empty() || !t.frozen_synapses.is_empty());
    if !tags_freeze && !has_frozen(creature) {
        return rule(tags);
    }
    let mut local = CompactionTags::default();
    let tags = match tags {
        Some(tags) => tags,
        None => &mut local,
    };
    let saved = tags.clone();
    tags.absorb_frozen_marks(creature);
    let Some(reference) = marked_reference(creature, tags) else {
        return rule(Some(tags));
    };
    let result = rule(Some(&mut *tags))?;
    if breaks_frozen(tags, &reference, result.rewritten()) {
        *tags = saved;
        return Ok(R::unchanged(creature));
    }
    Ok(result)
}

/// [`frozen_direct`] for a rule that cannot fail.
pub(crate) fn frozen_direct_infallible<R: DirectRewrite>(
    creature: &CreatureExport,
    tags: Option<&mut CompactionTags>,
    rule: impl FnOnce(Option<&mut CompactionTags>) -> R,
) -> R {
    match frozen_direct::<R, std::convert::Infallible>(creature, tags, |tags| Ok(rule(tags))) {
        Ok(result) => result,
        Err(never) => match never {},
    }
}

/// The creature with every frozen mark in `tags` written onto it, or `None`
/// when `tags` freezes nothing. The `None` arm costs no clone, so a creature
/// with nothing frozen pays nothing (Issue #964).
fn marked_reference(creature: &CreatureExport, tags: &CompactionTags) -> Option<CreatureExport> {
    if tags.frozen_neurons.is_empty() && tags.frozen_synapses.is_empty() {
        return None;
    }
    let mut marked = creature.clone_structure();
    tags.apply_frozen_marks(&mut marked);
    Some(marked)
}

/// Whether `next`, with `tags`' marks applied, breaks the frozen-topology
/// contract relative to `reference` (Issue #964).
fn breaks_frozen(tags: &CompactionTags, reference: &CreatureExport, next: &CreatureExport) -> bool {
    let mut marked = next.clone_structure();
    tags.apply_frozen_marks(&mut marked);
    check_frozen_topology(reference, &marked).is_err()
}

/// Whether the exactness probe applies to `creature` as its reference: it
/// carries a role-typed `IF` structure or a discontinuous squash neuron.
fn probe_armed(creature: &CreatureExport) -> bool {
    has_role_typed_if_structure(creature) || has_discontinuous_squash(creature)
}

/// Run the cleanup stage to stability (Issue #894).
///
/// The cleanup engine is already fixed-point internally, but the validated
/// dead-subgraph walk that follows it can expose one more engine pass; this
/// wrapper repeats the pair through [`iterate_to_stability`], with the caller's
/// deadline consulted before every rule.
fn cleanup_to_stability(
    creature: CreatureExport,
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
    passes: &mut usize,
) -> Result<CreatureExport, CompactError> {
    // Issue #964: `cleanup_step` enforces the frozen contract itself.
    iterate_to_stability(creature, steps, passes, |current, _, steps| {
        cleanup_step(current, tags, steps, clock)
    })
}

fn compact_pipeline(
    creature: &CreatureExport,
    options: &CompactOptions,
    mcmc: Option<McmcAcceptance<'_>>,
    tags: &mut CompactionTags,
    mut expired: impl FnMut() -> bool,
) -> Result<CompactReport, CompactError> {
    let clock = &mut Deadline {
        expired: &mut expired,
    };
    validate_creature_width(creature).map_err(CompactError::Creature)?;
    let nan_threshold = matches!(
        &options.mode,
        CompactMode::Aggressive { weight_threshold, .. } if weight_threshold.is_nan()
    );
    if nan_threshold {
        return Err(CompactError::Aggressive(AggressivePruneError::NanThreshold));
    }

    let mut steps = Vec::new();
    let mut passes = 0usize;
    let mut unity_constant = None;
    let pruned = match &options.mode {
        CompactMode::PostPrune => {
            cleanup_to_stability(creature.clone(), tags, &mut steps, clock, &mut passes)?
        }
        CompactMode::Safe => safe_pass_to_stability(
            creature.clone(),
            probe_armed(creature).then_some(creature),
            options.feedback_loop,
            mcmc,
            tags,
            &mut steps,
            clock,
            &mut passes,
        )?,
        CompactMode::Aggressive {
            weight_threshold,
            frozen_synapses,
        } => {
            let safe = safe_pass_to_stability(
                creature.clone(),
                probe_armed(creature).then_some(creature),
                options.feedback_loop,
                mcmc,
                tags,
                &mut steps,
                clock,
                &mut passes,
            )?;
            // Issue #895: the speculative prune always runs on the safe
            // stage's result, even when that stage recorded no step. A
            // rejected first safe pass leaves the input, so no failed safety
            // check is bypassed.
            let safe_recorded = !steps.is_empty();
            let pruned_creature = aggressive_pass(
                safe.clone(),
                *weight_threshold,
                frozen_synapses,
                tags,
                &mut steps,
                clock,
            )?;
            if !safe_recorded && steps.is_empty() {
                safe
            } else {
                let mut current = pruned_creature;
                // Issue #894: the aggressive pruning exposes simplifications
                // the safe rules missed; revisit them to stability.
                // No draws here: the call's one MCMC proposal round was the
                // safe stage's first pass.
                // Probed against the post-prune creature it starts from, and
                // armed by the call's input as well as by that creature: the
                // safe stage's accepted passes may have removed the IF or
                // discontinuous neuron that armed it, and the continuation
                // must not re-apply a rewrite the safe stage rejected.
                let reference =
                    (probe_armed(creature) || probe_armed(&current)).then(|| current.clone());
                current = safe_pass_to_stability(
                    current,
                    reference.as_ref(),
                    options.feedback_loop,
                    None,
                    tags,
                    &mut steps,
                    clock,
                    &mut passes,
                )?;
                current
            }
        }
        CompactMode::TraceDependent(pass) => {
            passes = 1;
            let (next, slot) = trace_dependent_pass(creature.clone(), pass, &mut steps, clock)?;
            unity_constant = slot;
            next
        }
    };

    Ok(finish_report(
        creature,
        &options.mode,
        pruned,
        steps,
        unity_constant,
        passes,
    ))
}

fn finish_report(
    creature: &CreatureExport,
    mode: &CompactMode,
    pruned: CreatureExport,
    steps: Vec<CompactStep>,
    unity_constant: Option<UnitySlot>,
    passes: usize,
) -> CompactReport {
    let old_neurons = creature.neurons.len()
        - creature
            .neurons
            .iter()
            .filter(|neuron| neuron.neuron_type == "output")
            .count();
    let provenance = CompactProvenance {
        crate_version: env!("CARGO_PKG_VERSION"),
        source_revision: COMPACT_SOURCE_REVISION,
        mode: mode_name(mode),
    };

    if steps.is_empty() {
        return CompactReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            steps,
            passes: passes.max(1),
            old_neurons,
            provenance,
            unity_constant: None,
        };
    }

    let input_forward_only = creature.forward_only;
    let mut creature = pruned;
    if !matches!(mode, CompactMode::PostPrune) {
        creature.memetic = None;
        if input_forward_only {
            creature.forward_only = true;
        }
    }
    CompactReport {
        creature,
        outcome: CompactOutcome::Changed,
        steps,
        passes: passes.max(1),
        old_neurons,
        provenance,
        unity_constant,
    }
}

/// Run the safe rules in TypeScript order, recording each one that changed.
fn safe_pass(
    creature: CreatureExport,
    feedback_loop: bool,
    mcmc: Option<McmcAcceptance<'_>>,
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
) -> Result<CreatureExport, CompactError> {
    let mut current = creature;

    // Rules 1 and 2 each rewrite at most one neuron per call, so they repeat
    // here until they report no change: a creature holding K independent
    // bypasses or relays then settles in one pass instead of K + 1 full passes
    // of the whole sequence. Every call removes a neuron, so each loop ends.
    // The deadline is consulted before every call; each rewrite is one step.
    // Every rewrite passes through `frozen_gated` (Issue #964): one that would
    // break the frozen contract is skipped, and the next rule still runs.
    loop {
        clock.check(steps)?;
        let bypass = frozen_gated_detached(tags, &mut current, |current, tags| {
            let bypass = bypass_complement_with_tags_unchecked(current, feedback_loop, tags);
            Ok(bypass.changed().then_some(bypass.creature))
        })?;
        let Some(next) = bypass else {
            break;
        };
        advance(steps, CompactRule::ComplementBypass, &mut current, next, 0);
    }

    loop {
        clock.check(steps)?;
        let chain = frozen_gated_detached(tags, &mut current, |current, tags| {
            let chain = fold_identity_chain_with_tags_unchecked(current, tags);
            Ok(chain.changed().then_some(chain.creature))
        })?;
        let Some(next) = chain else {
            break;
        };
        advance(steps, CompactRule::IdentityChainFold, &mut current, next, 0);
    }

    clock.check(steps)?;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, tags| {
        let collapsed = collapse_constant_if_with_tags_unchecked(current, tags);
        Ok(collapsed.changed().then_some(collapsed.creature))
    })? {
        advance(
            steps,
            CompactRule::ConstantIfCollapse,
            &mut current,
            next,
            0,
        );
    }

    clock.check(steps)?;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, tags| {
        let folded = fold_constants_with_tags_unchecked(current, tags);
        Ok(folded.changed().then_some(folded.creature))
    })? {
        advance(steps, CompactRule::ConstantFold, &mut current, next, 0);
    }

    clock.check(steps)?;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, tags| {
        let merged = merge_redundant_constants_with_tags_unchecked(current, tags);
        Ok(merged.changed().then_some(merged.creature))
    })? {
        advance(steps, CompactRule::ConstantMerge, &mut current, next, 0);
    }

    clock.check(steps)?;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, tags| {
        let merged = merge_parallel_bridges_with_tags_unchecked(current, tags)
            .map_err(CompactError::ParallelBridge)?;
        Ok((merged.removed_neurons > 0).then_some(merged.creature))
    })? {
        advance(
            steps,
            CompactRule::ParallelBridgeMerge,
            &mut current,
            next,
            0,
        );
    }

    if !feedback_loop {
        clock.check(steps)?;
        if let Some(next) = frozen_gated_detached(tags, &mut current, |current, _| {
            let backward = remove_backward_synapses_unchecked(current);
            Ok(backward.changed().then_some(backward.creature))
        })? {
            advance(
                steps,
                CompactRule::BackwardSynapseRemoval,
                &mut current,
                next,
                0,
            );
        }
    }

    clock.check(steps)?;
    let mut rescaled_neurons = 0;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, _| {
        let rescaled = simplify_large_weights_unchecked(current, mcmc);
        rescaled_neurons = rescaled.rescaled_neurons;
        Ok(rescaled.changed().then_some(rescaled.creature))
    })? {
        advance(
            steps,
            CompactRule::SimplifyLargeWeights,
            &mut current,
            next,
            rescaled_neurons,
        );
    }

    clock.check(steps)?;
    if let Some(next) = frozen_gated_detached(tags, &mut current, |current, _| {
        let zero =
            prune_zero_weight_synapses_with_unchecked(current, &NarrowZeroWeightOptions::default());
        Ok(zero.changed().then_some(zero.creature))
    })? {
        advance(steps, CompactRule::ZeroWeightPrune, &mut current, next, 0);
    }

    cleanup_step_into(&mut current, tags, steps, clock)?;
    Ok(current)
}

/// Run one compaction rule under the frozen-topology contract (Issue #964).
///
/// `rule` returns the rewritten creature, or `None` when it changed nothing.
/// With nothing frozen the rule runs as is, at no extra cost. Otherwise its
/// rewrite is admitted only when [`check_frozen_topology`] still holds against
/// `current`. A rewrite that only *removed* synapses is narrowed first: the
/// removals that touch frozen structure are put back and the rest are kept
/// (see [`restore_frozen_synapses`]). A rewrite that still breaks the rule is
/// skipped — `None`, with `tags` restored — and the caller moves on to its
/// next rule, so one frozen neighbourhood never holds back unrelated rewrites.
fn frozen_gated(
    tags: &mut CompactionTags,
    current: &CreatureExport,
    rule: impl FnOnce(&mut CompactionTags) -> Result<Option<CreatureExport>, CompactError>,
) -> Result<Option<CreatureExport>, CompactError> {
    frozen_gated_with_error(tags, current, rule)
}

/// Apply the shared frozen gate to a narrow rule with its own error type.
pub(crate) fn frozen_gated_with_error<E>(
    tags: &mut CompactionTags,
    current: &CreatureExport,
    rule: impl FnOnce(&mut CompactionTags) -> Result<Option<CreatureExport>, E>,
) -> Result<Option<CreatureExport>, E> {
    let reference = marked_reference(current, tags);
    let saved_tags = reference.as_ref().map(|_| tags.clone());
    let next = rule(tags)?;
    Ok(narrow_rewrite(tags, current, reference, saved_tags, next))
}

/// Run structural rules without copying their input record on a no-op.
/// Changed candidates receive the primitive's record policy before frozen narrowing,
/// so restoring an edge still does not resurrect a row the primitive pruned.
pub(crate) fn frozen_gated_detached<E>(
    tags: &mut CompactionTags,
    current: &mut CreatureExport,
    rule: impl FnOnce(&CreatureExport, &mut CompactionTags) -> Result<Option<CreatureExport>, E>,
) -> Result<Option<CreatureExport>, E> {
    let reference = marked_reference(current, tags);
    let saved_tags = reference.as_ref().map(|_| tags.clone());
    let record = current.memetic.take();
    // An empty record lets the primitive itself decide retain versus drop.
    current.memetic = record.as_ref().map(|_| MemeticExport::default());
    let next = rule(current, tags);
    current.memetic = record;
    let next = next?.map(|mut next| {
        if next.memetic.is_some() {
            next.memetic = current.memetic.clone();
            next.prune_memetic();
        }
        next
    });
    Ok(narrow_rewrite(tags, current, reference, saved_tags, next))
}

fn narrow_rewrite(
    tags: &mut CompactionTags,
    current: &CreatureExport,
    reference: Option<CreatureExport>,
    saved_tags: Option<CompactionTags>,
    next: Option<CreatureExport>,
) -> Option<CreatureExport> {
    let reference = match reference {
        Some(reference) => reference,
        None => return next,
    };
    let next = next?;
    if !breaks_frozen(tags, &reference, &next) {
        return Some(next);
    }
    let rule_tags = std::mem::replace(tags, saved_tags.expect("a frozen reference saves tags"));
    let restored = restore_frozen_synapses(tags, current, &next)
        .or_else(|| restore_frozen_neurons(tags, current, &next))
        .filter(|restored| !breaks_frozen(tags, &reference, restored))
        .filter(|restored| !same_content(current, restored));
    if let Some(restored) = &restored {
        *tags = narrowed_tags(rule_tags, tags, &next, restored);
    }
    restored
}

/// The tags for a narrowed rewrite: the rule's own tag moves for what it kept,
/// plus the saved entries for the structure put back (Issue #964). Resetting to
/// `saved` instead would drop every tag the kept part of the rewrite re-keyed.
fn narrowed_tags(
    mut kept: CompactionTags,
    saved: &CompactionTags,
    next: &CreatureExport,
    restored: &CreatureExport,
) -> CompactionTags {
    let in_next: HashSet<&str> = next.neurons.iter().map(|n| n.uuid.as_str()).collect();
    for neuron in restored
        .neurons
        .iter()
        .filter(|n| !in_next.contains(n.uuid.as_str()))
    {
        if let Some(entry) = saved.neurons.get(&neuron.uuid) {
            kept.neurons.insert(neuron.uuid.clone(), entry.clone());
        }
    }
    let next_keys: HashSet<_> = next
        .synapses
        .iter()
        .map(CompactionTags::synapse_key)
        .collect();
    for key in restored
        .synapses
        .iter()
        .map(CompactionTags::synapse_key)
        .filter(|key| !next_keys.contains(key))
    {
        if let Some(entry) = saved.synapses.get(&key) {
            kept.synapses.insert(key, entry.clone());
        }
    }
    kept.frozen_neurons
        .extend(saved.frozen_neurons.iter().cloned());
    kept.frozen_synapses
        .extend(saved.frozen_synapses.iter().cloned());
    kept.retain_for(restored);
    kept
}

/// `next` with every frozen neuron it removed from `current` put back, with
/// the synapses into them (Issue #964). Used for a cleanup step, which removes
/// whole dead neurons and reorders the lists.
///
/// Admitted only when nothing that survived changes value: every synapse put
/// back must end at a frozen neuron and start at an input or a neuron present
/// in the result, and a forward-only creature keeps every such edge forwards.
/// A frozen neuron removed with an outward synapse to a survivor cannot be put
/// back this way, so the caller's check rejects the rewrite instead.
fn restore_frozen_neurons(
    tags: &CompactionTags,
    current: &CreatureExport,
    next: &CreatureExport,
) -> Option<CreatureExport> {
    let survivors: HashSet<&str> = next.neurons.iter().map(|n| n.uuid.as_str()).collect();
    let is_frozen =
        |neuron: &NeuronExport| neuron.is_frozen() || tags.frozen_neurons.contains(&neuron.uuid);
    let missing: Vec<&NeuronExport> = current
        .neurons
        .iter()
        .filter(|n| is_frozen(n) && !survivors.contains(n.uuid.as_str()))
        .collect();
    let mut restored = next.clone();
    for neuron in &missing {
        // Before the first surviving neuron that followed it in `current`.
        let after = current
            .neurons
            .iter()
            .skip_while(|n| n.uuid != neuron.uuid)
            .skip(1)
            .find_map(|n| restored.neurons.iter().position(|r| r.uuid == n.uuid));
        let at = after.unwrap_or(restored.neurons.len());
        restored.neurons.insert(at, (*neuron).clone());
    }
    let present: HashSet<String> = restored.neurons.iter().map(|n| n.uuid.clone()).collect();
    let frozen_target = |uuid: &str| {
        restored
            .neurons
            .iter()
            .any(|n| n.uuid == uuid && is_frozen(n))
    };
    let mut pending: Vec<&SynapseExport> = Vec::new();
    let mut unmatched: Vec<&SynapseExport> = next.synapses.iter().collect();
    for synapse in &current.synapses {
        if let Some(found) = unmatched.iter().position(|kept| *kept == synapse) {
            unmatched.swap_remove(found);
        } else if tags.synapse_touches_frozen(synapse) {
            pending.push(synapse);
        }
    }
    if missing.is_empty() && pending.is_empty() {
        return None;
    }
    let position = |uuid: &str| restored.neurons.iter().position(|n| n.uuid == uuid);
    for synapse in &pending {
        let from_input = !current.neurons.iter().any(|n| n.uuid == synapse.from_uuid);
        if !frozen_target(&synapse.to_uuid) || !(from_input || present.contains(&synapse.from_uuid))
        {
            return None;
        }
        if restored.forward_only
            && !from_input
            && position(&synapse.from_uuid) >= position(&synapse.to_uuid)
        {
            return None;
        }
    }
    restored.synapses.extend(pending.into_iter().cloned());
    Some(restored)
}

/// `next` with every synapse it removed from `current` that touches frozen
/// structure put back, in `current`'s order (Issue #964).
///
/// Applies only to a removal-only rewrite: the same neurons, and `next`'s
/// synapses an in-order subsequence of `current`'s. Anything else is `None`.
fn restore_frozen_synapses(
    tags: &CompactionTags,
    current: &CreatureExport,
    next: &CreatureExport,
) -> Option<CreatureExport> {
    if current.neurons != next.neurons {
        return None;
    }
    let mut remaining = next.synapses.iter().peekable();
    let mut synapses = Vec::with_capacity(current.synapses.len());
    for synapse in &current.synapses {
        if remaining.peek().is_some_and(|kept| *kept == synapse) {
            remaining.next();
            synapses.push(synapse.clone());
        } else if tags.synapse_touches_frozen(synapse) {
            synapses.push(synapse.clone());
        }
    }
    if remaining.next().is_some() {
        return None;
    }
    let mut restored = next.clone();
    restored.synapses = synapses;
    Some(restored)
}

/// UUIDs of every neuron `creature` marks `frozen` or `tags` freezes
/// (Issue #964).
pub(crate) fn frozen_neuron_set<'a>(
    creature: &'a CreatureExport,
    tags: &'a CompactionTags,
) -> HashSet<&'a str> {
    creature
        .neurons
        .iter()
        .filter(|n| n.is_frozen())
        .map(|n| n.uuid.as_str())
        .chain(tags.frozen_neurons.iter().map(String::as_str))
        .collect()
}

/// The one rule for which synapses a speculative low-weight prune must leave
/// alone because of frozen structure (Issue #964): the synapse's own mark, the
/// tags' frozen synapse set, or an endpoint in `frozen_neurons` (see
/// [`frozen_neuron_set`]). The caller's own `frozen_synapses` keys are a
/// separate, caller-supplied pin and are matched by the callers.
pub(crate) fn pinned_by_frozen(
    tags: &CompactionTags,
    frozen_neurons: &HashSet<&str>,
    synapse: &SynapseExport,
) -> bool {
    synapse.is_frozen()
        || tags.synapse_frozen(synapse)
        || frozen_neurons.contains(synapse.from_uuid.as_str())
        || frozen_neurons.contains(synapse.to_uuid.as_str())
}

/// The aggressive pass: low-weight pruning over the safe result, then cleanup.
///
/// A frozen key is matched against the safe creature's synapses by its two
/// UUIDs and its role. A key the safe pass already removed matches nothing.
fn aggressive_pass(
    safe: CreatureExport,
    weight_threshold: f64,
    frozen_synapses: &[SynapseKey],
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
) -> Result<CreatureExport, CompactError> {
    let frozen_neurons = frozen_neuron_set(&safe, tags);
    let frozen_indices: Vec<usize> = safe
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, synapse)| {
            let role = parse_synapse_type(synapse.synapse_type.as_deref());
            pinned_by_frozen(tags, &frozen_neurons, synapse)
                || frozen_synapses.iter().any(|key| {
                    key.from_uuid == synapse.from_uuid
                        && key.to_uuid == synapse.to_uuid
                        && key.role == role
                })
        })
        .map(|(index, _)| index)
        .collect();

    clock.check(steps)?;
    let pruned = aggressive_prune(&safe, weight_threshold, &frozen_indices)
        .map_err(CompactError::Aggressive)?;
    if !pruned.changed() {
        return Ok(safe);
    }

    let mut current = safe;
    advance(
        steps,
        CompactRule::AggressivePrune,
        &mut current,
        pruned.creature,
        0,
    );
    cleanup_step_into(&mut current, tags, steps, clock)?;
    Ok(current)
}

/// The cleanup-only pass behind [`CompactMode::PostPrune`].
fn cleanup_step(
    creature: CreatureExport,
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
) -> Result<CreatureExport, CompactError> {
    let mut current = creature;
    cleanup_step_into(&mut current, tags, steps, clock)?;
    Ok(current)
}

/// Run cleanup on `current`, recording a step when it rewrites the content.
///
/// Cleanup reports `changed` for any difference, and its canonical form orders
/// the neuron and synapse lists. A reordering alone is not a rewrite, so it is
/// not recorded: the creature is taken, but no step and no change is reported.
fn cleanup_step_into(
    current: &mut CreatureExport,
    tags: &mut CompactionTags,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
) -> Result<(), CompactError> {
    clock.check(steps)?;
    let source: &CreatureExport = current;
    // The frozen step 10 comprises orphan cleanup followed by dead-subgraph
    // removal. Keep one deadline boundary and one report for that whole rule.
    let whole = frozen_gated(tags, source, |tags| {
        let outcome = cleanup_creature_with_tags_unchecked(source, CleanupOptions::default(), tags)
            .map_err(CompactError::Cleanup)?;
        Ok(Some(prune_dead_subgraphs_validated_owned(outcome.creature)))
    })?;
    // Issue #964: when the whole step would break the frozen contract, each
    // half is admitted on its own, so the half that leaves frozen structure
    // alone still runs.
    let reachable = match whole {
        Some(reachable) => reachable,
        None => {
            let orphans = frozen_gated(tags, source, |tags| {
                cleanup_creature_with_tags_unchecked(source, CleanupOptions::default(), tags)
                    .map(|outcome| Some(outcome.creature))
                    .map_err(CompactError::Cleanup)
            })?
            .unwrap_or_else(|| source.clone());
            frozen_gated(tags, &orphans, |_| {
                Ok(Some(prune_dead_subgraphs_validated(&orphans)))
            })?
            .unwrap_or(orphans)
        }
    };
    if !same_content(current, &reachable) {
        advance(steps, CompactRule::Cleanup, current, reachable, 0);
    } else {
        *current = reachable;
    }
    Ok(())
}

/// Whether two creatures hold the same neurons, synapses and memetic record,
/// ignoring the order the lists are written in.
pub(crate) fn same_content(a: &CreatureExport, b: &CreatureExport) -> bool {
    if a.input != b.input
        || a.output != b.output
        || a.semantic_version != b.semantic_version
        || a.forward_only != b.forward_only
        || a.memetic != b.memetic
        || a.neurons.len() != b.neurons.len()
        || a.synapses.len() != b.synapses.len()
    {
        return false;
    }
    if a.neurons == b.neurons && a.synapses == b.synapses {
        return true;
    }
    let mut a_neurons: Vec<_> = a.neurons.iter().collect();
    let mut b_neurons: Vec<_> = b.neurons.iter().collect();
    a_neurons.sort_by(|x, y| x.uuid.cmp(&y.uuid));
    b_neurons.sort_by(|x, y| x.uuid.cmp(&y.uuid));
    if a_neurons != b_neurons {
        return false;
    }
    let mut a_synapses: Vec<_> = a.synapses.iter().collect();
    let mut b_synapses: Vec<_> = b.synapses.iter().collect();
    let compare = |x: &&SynapseExport, y: &&SynapseExport| {
        (
            x.from_uuid.as_str(),
            x.to_uuid.as_str(),
            x.synapse_type.as_deref(),
        )
            .cmp(&(
                y.from_uuid.as_str(),
                y.to_uuid.as_str(),
                y.synapse_type.as_deref(),
            ))
            .then(x.weight.total_cmp(&y.weight))
    };
    a_synapses.sort_by(compare);
    b_synapses.sort_by(compare);
    a_synapses == b_synapses
}

/// The caller's deadline check, consulted before every rule.
struct Deadline<'a> {
    expired: &'a mut dyn FnMut() -> bool,
}

impl Deadline<'_> {
    /// Refuse to start another rule once the deadline has expired.
    fn check(&mut self, steps: &[CompactStep]) -> Result<(), CompactError> {
        if (self.expired)() {
            return Err(CompactError::DeadlineExceeded {
                steps_completed: steps.len(),
            });
        }
        Ok(())
    }
}

/// `compactUnused`: choose one traced hidden neuron, then remove it.
///
/// Returns the input unchanged, with no step, when no neuron is eligible or the
/// removal declines a non-finite bias. A unity constant the removal added is
/// returned so the caller can write its slot tag back.
fn trace_dependent_pass(
    creature: CreatureExport,
    pass: &TraceDependentPass,
    steps: &mut Vec<CompactStep>,
    clock: &mut Deadline<'_>,
) -> Result<(CreatureExport, Option<UnitySlot>), CompactError> {
    clock.check(steps)?;
    let choice = choose_unused_neuron(
        &creature,
        &pass.candidates,
        &pass.shuffled,
        pass.plank_constant,
    )
    .map_err(CompactError::UnusedChoice)?;
    let Some(choice) = choice else {
        return Ok((creature, None));
    };

    // Issue #908: the zero-weight reconnect is gone, so the caller's
    // `reconnect_draws` (kept on the pass for ABI parity) are never consumed.
    let removal = remove_neuron_unchecked(
        &creature,
        &choice.uuid,
        choice.activation,
        &pass.unity_slots,
        || pass.unity_uuid.clone(),
    );
    let Some(removal) = removal.map_err(CompactError::NeuronRemoval)? else {
        return Ok((creature, None));
    };

    let mut current = creature;
    advance(
        steps,
        CompactRule::UnusedNeuronRemoval,
        &mut current,
        removal.creature,
        0,
    );
    Ok((current, removal.unity_constant))
}

/// Replace `current` with `next`, recording the step that did it.
pub(crate) fn advance(
    steps: &mut Vec<CompactStep>,
    rule: CompactRule,
    current: &mut CreatureExport,
    next: CreatureExport,
    rescaled_neurons: usize,
) {
    let survivors: HashSet<&str> = next.neurons.iter().map(|n| n.uuid.as_str()).collect();
    let removed_neurons = current
        .neurons
        .iter()
        .filter(|neuron| !survivors.contains(neuron.uuid.as_str()))
        .map(|neuron| neuron.uuid.clone())
        .collect();
    steps.push(CompactStep {
        rule,
        removed_neurons,
        synapses_before: current.synapses.len(),
        synapses_after: next.synapses.len(),
        rescaled_neurons,
    });
    *current = next;
}

/// The wire name of a mode, as provenance reports it.
fn mode_name(mode: &CompactMode) -> &'static str {
    match mode {
        CompactMode::Safe => "safe",
        CompactMode::Aggressive { .. } => "aggressive",
        CompactMode::PostPrune => "postPrune",
        CompactMode::TraceDependent(_) => "traceDependent",
    }
}

/// The fixed-point loop's non-progress refusal (Issue #894). No public rule
/// can cycle — every rewrite removes structure or strictly improves a
/// penalty — so production cannot reach the refusal, and it is exercised
/// directly with a synthetic pass that flips a bias forever (AGENTS.md oracle
/// rule 5).
#[cfg(test)]
mod fixed_point_loop_tests {
    use super::*;
    use crate::creature::NeuronExport;

    fn output_only(extra_hidden: usize) -> CreatureExport {
        let mut neurons: Vec<NeuronExport> = (0..extra_hidden)
            .map(|i| NeuronExport {
                id: None,
                neuron_type: "hidden".to_string(),
                uuid: format!("h{i}"),
                bias: 0.0,
                squash: Some("IDENTITY".to_string()),
                tags: None,
                frozen: None,
            })
            .collect();
        neurons.push(NeuronExport {
            id: None,
            neuron_type: "output".to_string(),
            uuid: "output-0".to_string(),
            bias: 0.0,
            squash: Some("IDENTITY".to_string()),
            tags: None,
            frozen: None,
        });
        CreatureExport {
            input: 1,
            output: 1,
            neurons,
            synapses: Vec::new(),
            semantic_version: None,
            forward_only: true,
            memetic: None,
        }
    }

    /// A pass that always changes content: the last neuron's bias flips
    /// between 0 and 1, a two-state rewrite cycle.
    fn flip(mut creature: CreatureExport) -> CreatureExport {
        let last = creature.neurons.last_mut().unwrap();
        last.bias = 1.0 - last.bias;
        creature
    }

    #[test]
    fn a_rewrite_cycle_fails_as_not_stable_at_the_size_derived_cap() {
        for extra_hidden in [0, 5] {
            let creature = output_only(extra_hidden);
            // 8 + 4 · (neurons + synapses), neurons = extra_hidden + 1.
            let cap = 8 + 4 * (extra_hidden + 1);
            let mut steps = Vec::new();
            let mut passes = 0;
            let mut calls = 0;
            let result = iterate_to_stability(creature, &mut steps, &mut passes, |c, _, _| {
                calls += 1;
                Ok(flip(c))
            });
            assert!(
                matches!(
                    result,
                    Err(CompactError::Cleanup(CleanupError::NotStable { passes })) if passes == cap
                ),
                "{result:?}"
            );
            assert_eq!(calls, cap, "the loop stops at the cap, not later");
            assert_eq!(passes, cap);
        }
    }

    #[test]
    fn a_pass_that_settles_returns_without_reaching_the_cap() {
        let creature = output_only(0);
        let mut steps = Vec::new();
        // Starts at `passes = 3` to show the count accumulates across loops.
        let mut passes = 3;
        let mut remaining_changes = 2;
        let result = iterate_to_stability(creature.clone(), &mut steps, &mut passes, |c, _, _| {
            if remaining_changes == 0 {
                return Ok(c);
            }
            remaining_changes -= 1;
            Ok(flip(c))
        });
        // Two flips return the bias to 0, then the confirming pass.
        assert_eq!(result.expect("the pass settles"), creature);
        assert_eq!(passes, 3 + 3);
    }
}

#[cfg(test)]
mod content_comparison_tests {
    use super::same_content;
    use crate::creature::{CreatureExport, parse_creature_json};

    fn original_comparison(a: &CreatureExport, b: &CreatureExport) -> bool {
        let canonical = |c: &CreatureExport| {
            let mut c = c.clone();
            c.neurons.sort_by(|x, y| x.uuid.cmp(&y.uuid));
            c.synapses.sort_by(|x, y| {
                (&x.from_uuid, &x.to_uuid, &x.synapse_type)
                    .cmp(&(&y.from_uuid, &y.to_uuid, &y.synapse_type))
                    .then(x.weight.total_cmp(&y.weight))
            });
            c
        };
        canonical(a) == canonical(b)
    }

    #[test]
    fn content_equality_preserves_wire_fields_float_rules_and_stable_duplicate_order() {
        let a = parse_creature_json(
            r#"{"input":2,"output":1,"forwardOnly":true,
            "neurons":[{"uuid":"output-0","type":"output","bias":0.0,"squash":"IDENTITY"}],
            "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":-0.0},
                {"fromUUID":"input-1","toUUID":"output-0","weight":1.0}],
            "memetic":{"generation":3,"biases":{},"weights":{}}}"#,
        )
        .unwrap();
        let mut cases = vec![a.clone()];
        let mut b = a.clone();
        b.synapses.reverse();
        cases.push(b);
        let mut b = a.clone();
        b.input = 3;
        cases.push(b);
        let mut b = a.clone();
        b.output = 2;
        cases.push(b);
        let mut b = a.clone();
        b.forward_only = false;
        cases.push(b);
        let mut b = a.clone();
        b.semantic_version = Some("4.0.0".into());
        cases.push(b);
        let mut b = a.clone();
        b.memetic
            .as_mut()
            .unwrap()
            .extra
            .insert("generation".into(), 4.into());
        cases.push(b);
        let mut b = a.clone();
        b.neurons[0].bias = f64::NAN;
        cases.push(b);
        let mut b = a.clone();
        b.neurons[0].frozen = Some(false);
        cases.push(b);
        let mut b = a.clone();
        b.synapses[0].weight = 0.0;
        cases.push(b);
        let mut b = a.clone();
        b.synapses[0].weight = f64::NAN;
        cases.push(b);
        let mut b = a.clone();
        b.synapses[0].synapse_type = Some("standard".into());
        cases.push(b);
        let mut b = a.clone();
        b.synapses.push(b.synapses[0].clone());
        b.synapses.last_mut().unwrap().frozen = Some(true);
        cases.push(b.clone());
        b.synapses.swap(0, 2);
        cases.push(b);
        let mut b = a.clone();
        b.neurons.push(b.neurons[0].clone());
        b.neurons[1].bias = 1.0;
        cases.push(b.clone());
        b.neurons.swap(0, 1);
        cases.push(b);
        for a in &cases {
            for b in &cases {
                assert_eq!(
                    same_content(a, b),
                    original_comparison(a, b),
                    "{a:?} vs {b:?}"
                );
            }
        }
        assert!(
            same_content(&cases[0], &cases[1]),
            "list order alone is ignored"
        );
        assert!(
            !same_content(&cases[cases.len() - 1], &cases[cases.len() - 2]),
            "equal-key ordering remains stable"
        );
    }
}
