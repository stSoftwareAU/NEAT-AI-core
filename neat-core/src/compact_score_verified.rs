//! Score-verified speculative pruning (Issue #895).
//!
//! [`crate::aggressive_prune`] is structural and dataset-free: it names the
//! low-weight synapses that *might* be removable, but it measures no error.
//! This module is the shared driver that turns that speculation into a
//! decision. It owns the search; the **caller owns the scoring**, through a
//! closure, so core carries no scoring logic, no dataset and no cost function.
//!
//! The driver never asks for one scoring pass per edge. It tries every
//! candidate removal as one batch; a batch the scorer does not like is split
//! at its midpoint and each half is tried in turn (depth first, first half
//! first), so a creature with `n` candidates and a few harmful edges costs
//! roughly `k * log2(n)` scores rather than `n`.
//!
//! No second pruning rule lives here. Every trial is built by calling
//! [`crate::aggressive_prune`] with everything outside the batch frozen, so
//! that one owner's guards (frozen edges, `IF` role retention, the last inbound
//! edge of an output, non-finite weights) still apply. Each trial is then
//! compacted with the canonical engine in [`CompactMode::Safe`], so a hidden
//! neuron the pruning stranded is removed (or turned into a constant that
//! preserves its live bias) before the trial is scored, and the creature the
//! scorer sees is the creature that would be kept.
//!
//! Frozen structure (Issue #964) is pinned in every nomination and trial: a
//! synapse is left alone when it carries `frozen: true`, is in the tags'
//! frozen synapse set, or touches a neuron marked frozen on the creature or in
//! the tags, besides the caller's `frozen_synapses` keys. Before a changed
//! result is returned it is checked against the input with
//! [`crate::check_frozen_topology`], and a violation is refused as
//! [`CompactError::FrozenTopology`].
//!
//! The result is **approximate**: a trial is accepted only when the caller's
//! score is strictly higher than the best so far and the out-of-sample score,
//! when present, does not get worse. Nothing here claims behavioural exactness.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::aggressive_prune;
use crate::compact_aggressive_prune::AggressivePruneError;
use crate::compact_creature::{
    CompactError, CompactMode, CompactOptions, CompactOutcome, compact_creature_with_tags_until,
    frozen_neuron_set, pinned_by_frozen,
};
use crate::compact_tags::CompactionTags;
use crate::creature::{CreatureExport, SynapseExport, parse_synapse_type, validate_creature_width};
use crate::frozen_topology::check_frozen_topology;
use crate::prune_cleanup::SynapseKey;
use crate::synapse_type::SynapseType;

/// Inputs to [`score_verified_prune`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreVerifiedOptions {
    /// Edges with `|weight|` below this are candidates. `NaN` is refused.
    pub weight_threshold: f64,
    /// Edges the pruning must never remove, by `(from, to, role)`. A key that
    /// matches nothing is ignored.
    pub frozen_synapses: Vec<SynapseKey>,
    /// The caller's training flag, passed to the canonical compaction.
    pub feedback_loop: bool,
}

/// What the caller's scorer reports for one creature. Higher is better.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateScore {
    /// The in-sample score. Higher is better.
    pub score: f64,
    /// An optional held-out score. When present it must be present on every
    /// call, and a trial is rejected if it is lower than the best so far.
    pub out_of_sample: Option<f64>,
}

/// A caller-measured contribution of one synapse (Issue #895), for
/// [`score_verified_prune_ranked`].
///
/// Core holds no dataset, so it cannot measure how much an edge matters; a
/// caller that can (for example the mean `|weight * source activation|` over
/// its own sample) hands the number in. It is a **candidate-selection
/// heuristic only** and is compared with the same
/// [`ScoreVerifiedOptions::weight_threshold`]: an edge is nominated only when
/// both its `|weight|` and its contribution are below it, and every nominated
/// edge is still scored before it is removed.
#[derive(Debug, Clone, PartialEq)]
pub struct SynapseContribution {
    /// The synapse, by `(from, to, role)`. A key that matches nothing is
    /// ignored.
    pub key: SynapseKey,
    /// The measured contribution magnitude. A value that is not below the
    /// threshold — `NaN` included — keeps the edge out of the candidates.
    pub contribution: f64,
}

/// The result of [`score_verified_prune`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreVerifiedReport {
    /// The best creature found; a clone of the input when nothing was accepted.
    pub creature: CreatureExport,
    /// [`CompactOutcome::Changed`] when at least one batch was accepted.
    pub outcome: CompactOutcome,
    /// The score of the input after one [`CompactMode::Safe`] compaction (the
    /// input itself when it is already Safe-stable). Every trial is compared
    /// with a creature that differs from it only by the pruned batch and its
    /// consequences, so a gain the Safe rewrite alone brings is never credited
    /// to a batch.
    pub baseline: CandidateScore,
    /// The score of the accepted creature on a [`CompactOutcome::Changed`]
    /// result. On a no-op it equals [`baseline`](Self::baseline): the score of
    /// the Safe-compacted input, while [`creature`](Self::creature) is the
    /// unchanged input itself, which is not scored separately.
    pub best: CandidateScore,
    /// The synapses the accepted batches removed, in acceptance order.
    pub accepted: Vec<SynapseKey>,
    /// How many candidate synapses the structural pass nominated; exact zero
    /// weights are never nominated by `aggressive_prune`.
    pub candidates: usize,
    /// How many trials were scored, the baseline excluded. Never more than
    /// `2 * candidates - 1`, the size of the full bisection tree.
    pub candidate_scores: usize,
}

/// Why [`score_verified_prune`] returned no creature.
#[derive(Debug)]
pub enum ScoreVerifiedError<E> {
    /// Compaction, the width contract, the threshold or the deadline refused.
    Compact(CompactError),
    /// The caller's scorer failed.
    Scorer(E),
    /// The scorer returned a non-finite value (the offending one is carried).
    NonFiniteScore {
        /// The non-finite score or out-of-sample value.
        score: f64,
    },
    /// The scorer returned an out-of-sample value for some creatures and not
    /// for others.
    OutOfSampleMismatch,
}

impl<E: fmt::Display> fmt::Display for ScoreVerifiedError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compact(e) => write!(f, "Score-verified prune could not compact: {e}"),
            Self::Scorer(e) => write!(f, "Score-verified prune scorer failed: {e}"),
            Self::NonFiniteScore { score } => {
                write!(f, "Score-verified prune scorer returned non-finite {score}")
            }
            Self::OutOfSampleMismatch => write!(
                f,
                "Score-verified prune scorer returned an out-of-sample score for some creatures only"
            ),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for ScoreVerifiedError<E> {}

pub(crate) fn key_of(synapse: &SynapseExport) -> SynapseKey {
    SynapseKey {
        from_uuid: synapse.from_uuid.clone(),
        to_uuid: synapse.to_uuid.clone(),
        role: parse_synapse_type(synapse.synapse_type.as_deref()),
    }
}

/// Indices of `creature`'s synapses a caller key names.
fn caller_frozen(creature: &CreatureExport, keys: &HashSet<SynapseKey>) -> Vec<usize> {
    creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, synapse)| keys.contains(&key_of(synapse)))
        .map(|(index, _)| index)
        .collect()
}

fn check_finite<E>(score: CandidateScore) -> Result<CandidateScore, ScoreVerifiedError<E>> {
    if !score.score.is_finite() {
        return Err(ScoreVerifiedError::NonFiniteScore { score: score.score });
    }
    if let Some(oos) = score.out_of_sample
        && !oos.is_finite()
    {
        return Err(ScoreVerifiedError::NonFiniteScore { score: oos });
    }
    Ok(score)
}

/// Score one creature through the caller's scorer: poll `expired` first
/// ([`CompactError::DeadlineExceeded`] carrying `steps_completed`), then
/// refuse a non-finite result. The one scoring step both drivers share.
pub(crate) fn score_trial<E>(
    creature: &CreatureExport,
    steps_completed: usize,
    scorer: &mut impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    expired: &mut impl FnMut() -> bool,
) -> Result<CandidateScore, ScoreVerifiedError<E>> {
    if expired() {
        return Err(ScoreVerifiedError::Compact(
            CompactError::DeadlineExceeded { steps_completed },
        ));
    }
    check_finite(scorer(creature).map_err(ScoreVerifiedError::Scorer)?)
}

/// Whether `candidate` is an improvement on `best`: strictly higher in-sample
/// and no worse out of sample.
pub(crate) fn improves<E>(
    candidate: CandidateScore,
    best: CandidateScore,
) -> Result<bool, ScoreVerifiedError<E>> {
    let held_out_ok = match (candidate.out_of_sample, best.out_of_sample) {
        (Some(c), Some(b)) => c >= b,
        (None, None) => true,
        _ => return Err(ScoreVerifiedError::OutOfSampleMismatch),
    };
    Ok(candidate.score > best.score && held_out_ok)
}

/// Prune low-weight synapses, keeping a removal only when the caller's scorer
/// says the creature got strictly better.
///
/// `scorer` is called once on `creature` compacted with [`CompactMode::Safe`]
/// (the baseline) and then once per trial. Each trial is that same Safe-compacted creature with a batch
/// pruned and compacted again, so the comparison is like-for-like. When nothing
/// is accepted the original `creature` is returned unchanged, memetic record
/// included; on a [`CompactOutcome::Changed`] result the memetic record is
/// always dropped, as every changing [`CompactMode::Safe`] or
/// [`CompactMode::Aggressive`] compaction does, because the removals invalidate
/// the values tuned for the old creature.
///
/// There is no separate scoring budget: the search is bounded by construction
/// (at most `2n - 1` trial scores for `n` candidates, the full bisection tree)
/// and by the caller's existing deadline. `expired` is polled before every
/// scorer call and inside each trial's compaction; once it answers `true` the
/// driver refuses with [`CompactError::DeadlineExceeded`], the canonical
/// compaction's deadline contract, and the caller's tags are untouched.
///
/// The candidates are exactly the synapses [`aggressive_prune`] would remove
/// from the Safe-compacted input (it never offers exact zeros), ordered by `|weight|` ascending (ties in original order), with every `IF` `condition` edge after the rest (see [`score_verified_prune_ranked`]). They are
/// tried as one batch; a rejected batch is split at the midpoint and the first
/// half is tried next. A rejected single edge is dropped.
///
/// The result is approximate, not exact: it is the creature the caller's score
/// preferred, and nothing more is claimed.
///
/// On any error the caller's `tags` are untouched and no creature is returned.
///
/// # Errors
///
/// [`ScoreVerifiedError::Compact`] for a bad width, a `NaN` threshold, a failed
/// compaction or an expired deadline; [`ScoreVerifiedError::Scorer`] when the
/// scorer fails; [`ScoreVerifiedError::NonFiniteScore`] and
/// [`ScoreVerifiedError::OutOfSampleMismatch`] for a malformed score.
///
/// # Examples
///
/// ```
/// use neat_core::compact_tags::CompactionTags;
/// use neat_core::{
///     CandidateScore, CompactOutcome, CreatureExport, NeuronExport,
///     ScoreVerifiedOptions, SynapseExport, score_verified_prune,
/// };
///
/// let edge = |from: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: "output-0".to_string(),
///     weight,
///     synapse_type: None,
///     frozen: None,
/// };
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
///     synapses: vec![edge("input-0", 1.0), edge("input-1", 1e-6)],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let options = ScoreVerifiedOptions {
///     weight_threshold: 1e-3,
///     frozen_synapses: vec![],
///     feedback_loop: false,
/// };
/// let mut tags = CompactionTags::default();
/// // Prefer smaller creatures.
/// let report = score_verified_prune::<std::convert::Infallible>(
///     &creature,
///     &options,
///     &mut tags,
///     |c| Ok(CandidateScore { score: -(c.synapses.len() as f64), out_of_sample: None }),
///     || false,
/// )
/// .unwrap();
/// assert_eq!(report.outcome, CompactOutcome::Changed);
/// assert_eq!(report.creature.synapses.len(), 1);
/// assert_eq!(report.candidate_scores, 1);
/// ```
pub fn score_verified_prune<E>(
    creature: &CreatureExport,
    options: &ScoreVerifiedOptions,
    tags: &mut CompactionTags,
    scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    expired: impl FnMut() -> bool,
) -> Result<ScoreVerifiedReport, ScoreVerifiedError<E>> {
    score_verified_prune_ranked(creature, options, &[], tags, scorer, expired)
}

/// [`score_verified_prune`] with caller-measured contributions (Issue #895).
///
/// Everything [`score_verified_prune`] documents holds; `contributions` changes
/// only which synapses are nominated and the order they are batched in:
///
/// - **Selection.** A synapse with a contribution entry is nominated only when
///   that contribution is below `weight_threshold` as well as its `|weight|`.
///   A tiny weight on a large-magnitude source is therefore never offered.
/// - **Order.** Candidates are ordered by contribution where the caller gave
///   one and by `|weight|` otherwise, ascending, ties in original order.
/// - **IF decision boundary.** Every `IF` `condition` edge is ordered after
///   every other candidate, whatever its size. The condition is compared with
///   zero, so a tiny change can flip the branch. Keeping those edges in one
///   contiguous trailing run means a bisection split never interleaves them
///   with the other candidates; it does not test the boundary itself, which
///   only the caller's score can do.
///
/// An empty `contributions` slice is exactly [`score_verified_prune`] apart
/// from the condition-edge order.
///
/// # Errors
///
/// As [`score_verified_prune`].
pub fn score_verified_prune_ranked<E>(
    creature: &CreatureExport,
    options: &ScoreVerifiedOptions,
    contributions: &[SynapseContribution],
    tags: &mut CompactionTags,
    mut scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    mut expired: impl FnMut() -> bool,
) -> Result<ScoreVerifiedReport, ScoreVerifiedError<E>> {
    let compact_err = ScoreVerifiedError::Compact;
    if options.weight_threshold.is_nan() {
        return Err(compact_err(CompactError::Aggressive(
            AggressivePruneError::NanThreshold,
        )));
    }
    validate_creature_width(creature).map_err(|e| compact_err(CompactError::Creature(e)))?;

    let threshold = options.weight_threshold;
    let caller_keys: HashSet<SynapseKey> = options.frozen_synapses.iter().cloned().collect();

    // Compact the input once so the baseline and every trial share the same
    // Safe rewrite. The caller's tags are only touched through a clone.
    let mut start_tags = tags.clone();
    let start = compact_creature_with_tags_until(
        creature,
        &CompactOptions {
            mode: CompactMode::Safe,
            feedback_loop: options.feedback_loop,
        },
        None,
        &mut start_tags,
        &mut expired,
    )
    .map_err(compact_err)?
    .creature;

    let baseline = score_trial(&start, 0, &mut scorer, &mut expired)?;

    // The nominated candidates: what the one structural owner would remove.
    let measured: HashMap<&SynapseKey, f64> = contributions
        .iter()
        .map(|c| (&c.key, c.contribution))
        .collect();
    let selection_keys: HashSet<SynapseKey> = caller_keys
        .iter()
        .cloned()
        .chain(
            measured
                .iter()
                .filter(|(_, c)| c.is_nan() || **c >= threshold)
                .map(|(k, _)| (*k).clone()),
        )
        .collect();
    let mut nominated_pins = caller_frozen(&start, &selection_keys);
    {
        // Issue #964: struct marks and tags pin structure here as they do in
        // compaction's own aggressive pass.
        let frozen_neurons = frozen_neuron_set(&start, &start_tags);
        for (index, synapse) in start.synapses.iter().enumerate() {
            if pinned_by_frozen(&start_tags, &frozen_neurons, synapse)
                && !nominated_pins.contains(&index)
            {
                nominated_pins.push(index);
            }
        }
    }
    let nominated = aggressive_prune(&start, threshold, &nominated_pins)
        .map_err(|e| compact_err(CompactError::Aggressive(e)))?;
    let surviving: HashSet<SynapseKey> = nominated.creature.synapses.iter().map(key_of).collect();
    let mut ordered: Vec<(usize, &SynapseExport)> = start
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, s)| !surviving.contains(&key_of(s)))
        .collect();
    let rank = |synapse: &SynapseExport| {
        let key = key_of(synapse);
        let size = measured
            .get(&key)
            .copied()
            .unwrap_or_else(|| synapse.weight.abs());
        (key.role == SynapseType::Condition, size)
    };
    ordered.sort_by(|a, b| {
        let (a_condition, a_size) = rank(a.1);
        let (b_condition, b_size) = rank(b.1);
        a_condition
            .cmp(&b_condition)
            .then(a_size.total_cmp(&b_size))
            .then(a.0.cmp(&b.0))
    });
    let candidates: Vec<SynapseKey> = ordered.iter().map(|(_, s)| key_of(s)).collect();
    let candidate_count = candidates.len();

    let mut current = start;
    let mut current_tags = start_tags;
    let mut best = baseline;
    let mut accepted: Vec<SynapseKey> = Vec::new();
    let mut candidate_scores = 0usize;
    let mut stack: Vec<Vec<SynapseKey>> = Vec::new();
    if !candidates.is_empty() {
        stack.push(candidates);
    }

    while let Some(group) = stack.pop() {
        let present: HashSet<SynapseKey> = current.synapses.iter().map(key_of).collect();
        let group: Vec<SynapseKey> = group.into_iter().filter(|k| present.contains(k)).collect();
        if group.is_empty() {
            continue;
        }

        let in_group: HashSet<&SynapseKey> = group.iter().collect();
        let frozen_neurons = frozen_neuron_set(&current, &current_tags);
        let frozen: Vec<usize> = current
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                let key = key_of(s);
                !in_group.contains(&key)
                    || caller_keys.contains(&key)
                    || pinned_by_frozen(&current_tags, &frozen_neurons, s)
            })
            .map(|(index, _)| index)
            .collect();
        let trial = aggressive_prune(&current, threshold, &frozen)
            .map_err(|e| compact_err(CompactError::Aggressive(e)))?;
        if !trial.changed() {
            continue;
        }
        let kept: HashSet<SynapseKey> = trial.creature.synapses.iter().map(key_of).collect();
        let removed: Vec<SynapseKey> = group
            .iter()
            .filter(|k| !kept.contains(*k))
            .cloned()
            .collect();

        let mut trial_tags = current_tags.clone();
        trial_tags.retain_for(&trial.creature);
        let report = compact_creature_with_tags_until(
            &trial.creature,
            &CompactOptions {
                mode: CompactMode::Safe,
                feedback_loop: options.feedback_loop,
            },
            None,
            &mut trial_tags,
            &mut expired,
        )
        .map_err(compact_err)?;
        let compacted = report.creature;

        let score = score_trial(&compacted, candidate_scores, &mut scorer, &mut expired)?;
        candidate_scores += 1;
        if improves(score, best)? {
            trial_tags.retain_for(&compacted);
            current = compacted;
            current_tags = trial_tags;
            best = score;
            accepted.extend(removed);
        } else if group.len() > 1 {
            let (first, second) = group.split_at(group.len() / 2);
            stack.push(second.to_vec());
            stack.push(first.to_vec());
        }
    }

    if accepted.is_empty() {
        return Ok(ScoreVerifiedReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            baseline,
            best: baseline,
            accepted,
            candidates: candidate_count,
            candidate_scores,
        });
    }
    // Every Changed result drops the memetic record, whether or not the Safe
    // trial compaction recorded a step of its own: the accepted removals alone
    // invalidate it (the same rule `CompactMode::Aggressive` applies).
    current.memetic = None;
    // Backstop (Issue #964): the pins above keep frozen structure out of every
    // trial, so this holds by construction; a violation is refused, not kept.
    {
        let mut reference = creature.clone();
        tags.apply_frozen_marks(&mut reference);
        let mut result = current.clone();
        tags.apply_frozen_marks(&mut result);
        check_frozen_topology(&reference, &result)
            .map_err(|e| compact_err(CompactError::FrozenTopology(e)))?;
    }
    current_tags.retain_for(&current);
    *tags = current_tags;
    Ok(ScoreVerifiedReport {
        creature: current,
        outcome: CompactOutcome::Changed,
        baseline,
        best,
        accepted,
        candidates: candidate_count,
        candidate_scores,
    })
}
