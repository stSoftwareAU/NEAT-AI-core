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
//! | `Aggressive` | `compactCreatureVariants`: `aggressivePrune` on the safe result, then cleanup; no variant at all when the safe pass changed nothing |
//! | `PostPrune` | the cleanup tail of `buildSafeCompact` (step 10), run alone |
//!
//! # Rule order
//!
//! | TypeScript step | Here |
//! |---|---|
//! | 1. at most one COMPLEMENT bypass per call | [`bypass_complement`] |
//! | 2. IDENTITY chain fold, one relay per call | [`fold_identity_chain`] |
//! | 3. `collapseConstantIf` | [`collapse_constant_if`] |
//! | 4. `foldConstants` | [`fold_constants`] |
//! | 5. `mergeRedundantConstants` | [`merge_redundant_constants`] |
//! | 6. `mergeParallelBridges` | [`merge_parallel_bridges`] |
//! | 7. `removeBackwardSynapses` when not in a feedback loop | [`remove_backward_synapses`] |
//! | 8. `simplifyLargeWeights` | [`simplify_large_weights`] with no MCMC |
//! | 9. `pruneZeroWeightSynapses` | [`prune_zero_weight_synapses`] |
//! | 10. `cleanupOrphanedNeurons` and `pruneDeadSubgraphs` | [`cleanup_creature`] |
//! | role-typed `IF` exactness probe, which discards the whole result | `exact_behaviour_preserved` on `Safe`, and on the safe stage of `Aggressive` (Issue #814) |
//!
//! Every safe step of the frozen `buildSafeCompact` is composed here. Steps 2
//! and 7 carry guards stricter than TypeScript (listing order and `IF`
//! reachability for the chain fold; aggregate targets, non-finite weights and
//! the last inbound of an output for the backward removal), each documented on
//! its primitive.
//!
//! # What the caller keeps
//!
//! Scoring and selection between the safe and aggressive results, tags,
//! `compactUnused`'s trace-dependent choice (see
//! [`crate::compact_unused_choice`] and [`crate::compact_remove_neuron`]), and
//! deadlines all stay with the host.
//!
//! # Outcome and memetic data
//!
//! A pass that records no step is [`CompactOutcome::NoOp`] and returns the
//! input unchanged, memetic record included. A safe result that the exactness
//! probe discards (Issue #814) is also a `NoOp`: its steps are cleared, so the
//! input comes back unchanged and `Aggressive` has no safe result to prune.
//! A pass that records a step is [`CompactOutcome::Changed`]: in `Safe` and
//! `Aggressive` the memetic record is dropped, because every rewrite
//! invalidates the values tuned for the old creature, as TypeScript's
//! `delete memetic` does. `forward_only` is kept when the input carried it.
//! `PostPrune` leaves the memetic record to cleanup, whose own contract
//! governs it.

use std::collections::HashSet;
use std::fmt;

use crate::compact_aggressive_prune::{AggressivePruneError, aggressive_prune};
use crate::compact_backward_synapse::remove_backward_synapses;
use crate::compact_behaviour_guard::{exact_behaviour_preserved, has_role_typed_if_structure};
use crate::compact_complement_bypass::bypass_complement;
use crate::compact_constant_fold::fold_constants;
use crate::compact_constant_merge::merge_redundant_constants;
use crate::compact_identity_chain::fold_identity_chain;
use crate::compact_if_collapse::collapse_constant_if;
use crate::compact_parallel_bridge::{ParallelBridgeMergeError, merge_parallel_bridges};
use crate::compact_simplify_large_weights::simplify_large_weights;
use crate::compact_zero_weight::prune_zero_weight_synapses;
use crate::creature::{CreatureError, CreatureExport, parse_synapse_type, validate_creature_width};
use crate::prune_cleanup::{CleanupError, SynapseKey, cleanup_creature};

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
    /// Only runs when the safe pass changed something. A `frozen_synapses` key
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
    /// [`bypass_complement`].
    ComplementBypass,
    /// [`fold_identity_chain`].
    IdentityChainFold,
    /// [`collapse_constant_if`].
    ConstantIfCollapse,
    /// [`fold_constants`].
    ConstantFold,
    /// [`merge_redundant_constants`].
    ConstantMerge,
    /// [`merge_parallel_bridges`].
    ParallelBridgeMerge,
    /// [`remove_backward_synapses`].
    BackwardSynapseRemoval,
    /// [`simplify_large_weights`].
    SimplifyLargeWeights,
    /// [`prune_zero_weight_synapses`].
    ZeroWeightPrune,
    /// [`aggressive_prune`].
    AggressivePrune,
    /// [`cleanup_creature`].
    Cleanup,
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
    /// `"safe"`, `"aggressive"` or `"postPrune"`.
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
    /// Input neurons that are not outputs, the TypeScript `old-neurons` count.
    pub old_neurons: usize,
    /// Crate version, source revision and mode.
    pub provenance: CompactProvenance,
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
}

impl fmt::Display for CompactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Creature(e) => e.fmt(f),
            Self::ParallelBridge(e) => e.fmt(f),
            Self::Aggressive(e) => e.fmt(f),
            Self::Cleanup(e) => e.fmt(f),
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
/// and [`CompactError::Cleanup`] when cleanup refuses the creature.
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
///         NeuronExport { id: None, neuron_type: "hidden".into(), uuid: "h".into(), bias: 0.0, squash: Some("COMPLEMENT".into()) },
///         NeuronExport { id: None, neuron_type: "output".into(), uuid: "output-0".into(), bias: 0.0, squash: Some("IDENTITY".into()) },
///     ],
///     synapses: vec![
///         SynapseExport { from_uuid: "input-0".into(), to_uuid: "h".into(), weight: 1.0, synapse_type: None },
///         SynapseExport { from_uuid: "h".into(), to_uuid: "output-0".into(), weight: 1.0, synapse_type: None },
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
    validate_creature_width(creature).map_err(CompactError::Creature)?;
    let nan_threshold = matches!(
        &options.mode,
        CompactMode::Aggressive { weight_threshold, .. } if weight_threshold.is_nan()
    );
    if nan_threshold {
        return Err(CompactError::Aggressive(AggressivePruneError::NanThreshold));
    }

    let input_forward_only = creature.forward_only;
    let mut steps = Vec::new();
    let pruned = match &options.mode {
        CompactMode::PostPrune => cleanup_step(creature.clone(), &mut steps)?,
        CompactMode::Safe => {
            let safe = safe_pass(creature.clone(), options.feedback_loop, &mut steps)?;
            exactness_probe(creature, safe, &mut steps)
        }
        CompactMode::Aggressive {
            weight_threshold,
            frozen_synapses,
        } => {
            let safe = safe_pass(creature.clone(), options.feedback_loop, &mut steps)?;
            let safe = exactness_probe(creature, safe, &mut steps);
            if steps.is_empty() {
                safe
            } else {
                aggressive_pass(safe, *weight_threshold, frozen_synapses, &mut steps)?
            }
        }
    };

    let old_neurons = creature.neurons.len()
        - creature
            .neurons
            .iter()
            .filter(|neuron| neuron.neuron_type == "output")
            .count();
    let provenance = CompactProvenance {
        crate_version: env!("CARGO_PKG_VERSION"),
        source_revision: COMPACT_SOURCE_REVISION,
        mode: mode_name(&options.mode),
    };

    if steps.is_empty() {
        return Ok(CompactReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            steps,
            old_neurons,
            provenance,
        });
    }

    let mut creature = pruned;
    if !matches!(options.mode, CompactMode::PostPrune) {
        creature.memetic = None;
        if input_forward_only {
            creature.forward_only = true;
        }
    }
    Ok(CompactReport {
        creature,
        outcome: CompactOutcome::Changed,
        steps,
        old_neurons,
        provenance,
    })
}

/// Run the safe rules in TypeScript order, recording each one that changed.
fn safe_pass(
    creature: CreatureExport,
    feedback_loop: bool,
    steps: &mut Vec<CompactStep>,
) -> Result<CreatureExport, CompactError> {
    let mut current = creature;

    let bypass = bypass_complement(&current, feedback_loop);
    if bypass.changed() {
        advance(
            steps,
            CompactRule::ComplementBypass,
            &mut current,
            bypass.creature,
            0,
        );
    }

    let chain = fold_identity_chain(&current);
    if chain.changed() {
        advance(
            steps,
            CompactRule::IdentityChainFold,
            &mut current,
            chain.creature,
            0,
        );
    }

    let collapsed = collapse_constant_if(&current);
    if collapsed.changed() {
        advance(
            steps,
            CompactRule::ConstantIfCollapse,
            &mut current,
            collapsed.creature,
            0,
        );
    }

    let folded = fold_constants(&current);
    if folded.changed() {
        advance(
            steps,
            CompactRule::ConstantFold,
            &mut current,
            folded.creature,
            0,
        );
    }

    let merged_constants = merge_redundant_constants(&current);
    if merged_constants.changed() {
        advance(
            steps,
            CompactRule::ConstantMerge,
            &mut current,
            merged_constants.creature,
            0,
        );
    }

    let merged = merge_parallel_bridges(&current).map_err(CompactError::ParallelBridge)?;
    if merged.removed_neurons > 0 {
        advance(
            steps,
            CompactRule::ParallelBridgeMerge,
            &mut current,
            merged.creature,
            0,
        );
    }

    if !feedback_loop {
        let backward = remove_backward_synapses(&current);
        if backward.changed() {
            advance(
                steps,
                CompactRule::BackwardSynapseRemoval,
                &mut current,
                backward.creature,
                0,
            );
        }
    }

    let rescaled = simplify_large_weights(&current, None);
    if rescaled.changed() {
        let count = rescaled.rescaled_neurons;
        advance(
            steps,
            CompactRule::SimplifyLargeWeights,
            &mut current,
            rescaled.creature,
            count,
        );
    }

    let zero = prune_zero_weight_synapses(&current);
    if zero.changed() {
        advance(
            steps,
            CompactRule::ZeroWeightPrune,
            &mut current,
            zero.creature,
            0,
        );
    }

    cleanup_step_into(&mut current, steps)?;
    Ok(current)
}

/// The role-typed `IF` exactness probe (Issue #814), the last check of
/// `buildSafeCompact`.
///
/// When the input carries a role-typed `IF` structure and the safe pass changed
/// it, a safe result whose probe outputs move is discarded as a whole: the steps
/// are cleared and the input is returned unchanged, so the pass reports `NoOp`.
/// Only `Safe` and the safe stage of `Aggressive` run it. `PostPrune` does not,
/// as in TypeScript.
fn exactness_probe(
    input: &CreatureExport,
    safe: CreatureExport,
    steps: &mut Vec<CompactStep>,
) -> CreatureExport {
    if !steps.is_empty()
        && has_role_typed_if_structure(input)
        && !exact_behaviour_preserved(input, &safe)
    {
        steps.clear();
        return input.clone();
    }
    safe
}

/// The aggressive pass: low-weight pruning over the safe result, then cleanup.
///
/// A frozen key is matched against the safe creature's synapses by its two
/// UUIDs and its role. A key the safe pass already removed matches nothing.
fn aggressive_pass(
    safe: CreatureExport,
    weight_threshold: f64,
    frozen_synapses: &[SynapseKey],
    steps: &mut Vec<CompactStep>,
) -> Result<CreatureExport, CompactError> {
    let frozen_indices: Vec<usize> = safe
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, synapse)| {
            let role = parse_synapse_type(synapse.synapse_type.as_deref());
            frozen_synapses.iter().any(|key| {
                key.from_uuid == synapse.from_uuid
                    && key.to_uuid == synapse.to_uuid
                    && key.role == role
            })
        })
        .map(|(index, _)| index)
        .collect();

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
    cleanup_step_into(&mut current, steps)?;
    Ok(current)
}

/// The cleanup-only pass behind [`CompactMode::PostPrune`].
fn cleanup_step(
    creature: CreatureExport,
    steps: &mut Vec<CompactStep>,
) -> Result<CreatureExport, CompactError> {
    let mut current = creature;
    cleanup_step_into(&mut current, steps)?;
    Ok(current)
}

/// Run cleanup on `current`, recording a step when it rewrites the content.
///
/// Cleanup reports `changed` for any difference, and its canonical form orders
/// the neuron and synapse lists. A reordering alone is not a rewrite, so it is
/// not recorded: the creature is taken, but no step and no change is reported.
fn cleanup_step_into(
    current: &mut CreatureExport,
    steps: &mut Vec<CompactStep>,
) -> Result<(), CompactError> {
    let outcome = cleanup_creature(current).map_err(CompactError::Cleanup)?;
    if outcome.changed && !same_content(current, &outcome.creature) {
        advance(steps, CompactRule::Cleanup, current, outcome.creature, 0);
    } else {
        *current = outcome.creature;
    }
    Ok(())
}

/// Whether two creatures hold the same neurons, synapses and memetic record,
/// ignoring the order the lists are written in.
fn same_content(a: &CreatureExport, b: &CreatureExport) -> bool {
    canonical_order(a) == canonical_order(b)
}

/// `creature` with its neurons and synapses sorted into one fixed order.
fn canonical_order(creature: &CreatureExport) -> CreatureExport {
    let mut sorted = creature.clone();
    sorted
        .neurons
        .sort_by(|x, y| x.uuid.as_str().cmp(y.uuid.as_str()));
    sorted.synapses.sort_by(|x, y| {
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
    });
    sorted
}

/// Replace `current` with `next`, recording the step that did it.
fn advance(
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
    }
}
