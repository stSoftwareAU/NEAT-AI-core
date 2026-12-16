//! One uncompensated smooth-synapse deletion per candidate (Issue #917).
//!
//! Core proposes; the caller scores. Nothing here scans a corpus: the caller
//! measures each source's observed range (`max - min` of its value over its own
//! corpus) and hands it in, and core orders the deletable synapses by
//! `|weight| * range`, smallest first.
//!
//! Each candidate is the parent minus **exactly one** synapse. The bias is
//! unchanged, no neuron is removed and nothing else is rewritten (no
//! compaction runs). Candidates are never batched, because one losing edge in
//! a batch hides a smaller edge that would win alone.
//!
//! Only untyped synapses into a smooth (continuous, non-aggregate) neuron are
//! eligible; typed edges, aggregates and discontinuous squashes belong to the
//! passes that own them.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::compact_constant_fold::untyped;
use crate::compact_creature::{CompactOutcome, frozen_neuron_set, pinned_by_frozen};
use crate::compact_score_verified::{
    CandidateScore, ScoreVerifiedError, improves, key_of, score_trial,
};
use crate::compact_tags::CompactionTags;
use crate::creature::{
    CreatureError, CreatureExport, NeuronExport, SynapseExport, parse_squash_name,
    validate_creature_width,
};
use crate::prune_cleanup::SynapseKey;

/// Lower bound (inclusive) of the weight band that is never proposed: weights
/// with `|weight|` in `[SKIPPED_WEIGHT_BAND_LOW, SKIPPED_WEIGHT_BAND_HIGH]`
/// lost when scored as one sweep (Issue #917).
pub const SKIPPED_WEIGHT_BAND_LOW: f64 = 1e-6;
/// Upper bound (inclusive) of the skipped weight band; see
/// [`SKIPPED_WEIGHT_BAND_LOW`].
pub const SKIPPED_WEIGHT_BAND_HIGH: f64 = 3e-6;

/// A caller-measured observed range of one source neuron.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceRange {
    /// The source neuron's UUID (`input-N` for an input).
    pub source_uuid: String,
    /// `max - min` of the source's value over the caller's own corpus. Must be
    /// finite and not negative.
    pub range: f64,
}

/// One proposed deletion.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothSynapseDeletion {
    /// The synapse to delete, by `(from, to, role)`; the role is `Standard`.
    pub key: SynapseKey,
    /// The synapse's weight.
    pub weight: f64,
    /// The caller-measured range of its source.
    pub source_range: f64,
    /// `|weight| * source_range`; candidates are ordered by this, ascending.
    pub product: f64,
}

/// Why a proposal was refused.
///
/// Not `Clone` or `PartialEq`, because [`CreatureError`] is neither.
#[derive(Debug)]
pub enum SmoothDeletionError {
    /// The creature's width contract failed.
    Creature(CreatureError),
    /// A source range was `NaN`, infinite or negative.
    InvalidSourceRange {
        /// The source the range names.
        source_uuid: String,
        /// The offending range.
        range: f64,
    },
    /// The same source was named by more than one range.
    DuplicateSourceRange {
        /// The source named twice.
        source_uuid: String,
    },
}

impl fmt::Display for SmoothDeletionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Creature(e) => write!(f, "Smooth deletion refused the creature: {e}"),
            Self::InvalidSourceRange { source_uuid, range } => write!(
                f,
                "Source range for {source_uuid} must be finite and not negative, got {range}"
            ),
            Self::DuplicateSourceRange { source_uuid } => {
                write!(f, "Source {source_uuid} has more than one range")
            }
        }
    }
}

impl std::error::Error for SmoothDeletionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Creature(e) => Some(e),
            _ => None,
        }
    }
}

/// Whether the destination squash is a continuous weighted-sum squash.
fn is_smooth_destination(neuron: Option<&NeuronExport>) -> bool {
    neuron
        .and_then(|n| n.squash.as_deref())
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(|squash| !squash.is_aggregate() && !squash.is_discontinuous())
}

/// Neuron lookup and synapse counts per neuron UUID, built once per call.
struct Index<'a> {
    neurons: HashMap<&'a str, &'a NeuronExport>,
    inward: HashMap<&'a str, usize>,
    outward: HashMap<&'a str, usize>,
}

fn build_index(creature: &CreatureExport) -> Index<'_> {
    let neurons = creature
        .neurons
        .iter()
        .map(|n| (n.uuid.as_str(), n))
        .collect();
    let mut inward: HashMap<&str, usize> = HashMap::new();
    let mut outward: HashMap<&str, usize> = HashMap::new();
    for s in &creature.synapses {
        *inward.entry(s.to_uuid.as_str()).or_default() += 1;
        *outward.entry(s.from_uuid.as_str()).or_default() += 1;
    }
    Index {
        neurons,
        inward,
        outward,
    }
}

/// The one eligibility rule shared by proposal and deletion.
///
/// `frozen_neurons` is [`frozen_neuron_set`] for the creature, built once per
/// call; a synapse [`pinned_by_frozen`] it is never eligible (Issue #964).
fn is_eligible(
    index: &Index<'_>,
    synapse: &SynapseExport,
    tags: &CompactionTags,
    frozen_neurons: &HashSet<&str>,
) -> bool {
    if !untyped(synapse) {
        return false;
    }
    let magnitude = synapse.weight.abs();
    if !synapse.weight.is_finite()
        || synapse.weight == 0.0
        || (SKIPPED_WEIGHT_BAND_LOW..=SKIPPED_WEIGHT_BAND_HIGH).contains(&magnitude)
    {
        return false;
    }
    if !is_smooth_destination(index.neurons.get(synapse.to_uuid.as_str()).copied()) {
        return false;
    }
    if index
        .inward
        .get(synapse.to_uuid.as_str())
        .copied()
        .unwrap_or(0)
        < 2
    {
        return false;
    }
    let needs_outward = index
        .neurons
        .get(synapse.from_uuid.as_str())
        .is_some_and(|n| n.neuron_type == "hidden" || n.neuron_type == "constant");
    if needs_outward
        && index
            .outward
            .get(synapse.from_uuid.as_str())
            .copied()
            .unwrap_or(0)
            < 2
    {
        return false;
    }
    !pinned_by_frozen(tags, frozen_neurons, synapse)
}

/// Propose single-synapse deletions, smallest `|weight| * source range` first.
///
/// A synapse is proposed only when it is untyped, its weight is finite,
/// non-zero and outside the skipped band
/// ([`SKIPPED_WEIGHT_BAND_LOW`]..=[`SKIPPED_WEIGHT_BAND_HIGH`]), its destination
/// is a listed neuron with a smooth squash and at least two inward synapses,
/// a hidden or constant source keeps another outward synapse, the synapse is
/// not frozen (its own `frozen` mark or `tags`) and touches no frozen neuron at
/// either end (a `frozen` struct mark or `tags`' frozen neurons; Issue #964), and the caller supplied a
/// range for its source. Ties keep the creature's synapse order. A range for a
/// UUID that is no source is ignored.
///
/// # Errors
///
/// [`SmoothDeletionError::Creature`] for a bad width,
/// [`SmoothDeletionError::InvalidSourceRange`] for a `NaN`, infinite or
/// negative range, [`SmoothDeletionError::DuplicateSourceRange`] when a source
/// is named twice.
///
/// # Examples
///
/// ```
/// use neat_core::compact_tags::CompactionTags;
/// use neat_core::{
///     CreatureExport, NeuronExport, SourceRange, SynapseExport,
///     propose_smooth_synapse_deletions,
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
///     synapses: vec![edge("input-0", 1e-4), edge("input-1", 1e-5)],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let ranges = [
///     SourceRange { source_uuid: "input-0".to_string(), range: 1e-3 },
///     SourceRange { source_uuid: "input-1".to_string(), range: 1.0 },
/// ];
/// let proposals =
///     propose_smooth_synapse_deletions(&creature, &ranges, &CompactionTags::default()).unwrap();
/// // 1e-4 * 1e-3 = 1e-7 sorts before 1e-5 * 1.0 = 1e-5.
/// assert_eq!(proposals[0].key.from_uuid, "input-0");
/// assert_eq!(proposals[1].key.from_uuid, "input-1");
/// ```
pub fn propose_smooth_synapse_deletions(
    creature: &CreatureExport,
    source_ranges: &[SourceRange],
    tags: &CompactionTags,
) -> Result<Vec<SmoothSynapseDeletion>, SmoothDeletionError> {
    validate_creature_width(creature).map_err(SmoothDeletionError::Creature)?;
    let mut ranges: HashMap<&str, f64> = HashMap::new();
    for r in source_ranges {
        if !r.range.is_finite() || r.range < 0.0 {
            return Err(SmoothDeletionError::InvalidSourceRange {
                source_uuid: r.source_uuid.clone(),
                range: r.range,
            });
        }
        if ranges.insert(r.source_uuid.as_str(), r.range).is_some() {
            return Err(SmoothDeletionError::DuplicateSourceRange {
                source_uuid: r.source_uuid.clone(),
            });
        }
    }

    let lookup = build_index(creature);
    let frozen_neurons = frozen_neuron_set(creature, tags);
    let mut found: Vec<(usize, SmoothSynapseDeletion)> = creature
        .synapses
        .iter()
        .enumerate()
        .filter_map(|(index, s)| {
            let range = *ranges.get(s.from_uuid.as_str())?;
            if !is_eligible(&lookup, s, tags, &frozen_neurons) {
                return None;
            }
            Some((
                index,
                SmoothSynapseDeletion {
                    key: key_of(s),
                    weight: s.weight,
                    source_range: range,
                    product: s.weight.abs() * range,
                },
            ))
        })
        .collect();
    found.sort_by(|a, b| a.1.product.total_cmp(&b.1.product).then(a.0.cmp(&b.0)));
    Ok(found.into_iter().map(|(_, d)| d).collect())
}

/// The creature minus the one synapse `deletion` names.
///
/// Returns `None` unless exactly one untyped synapse matches the key and it is
/// still eligible in **this** creature (its current weight, degrees and
/// frozen state decide: a synapse that is frozen, or touches a frozen neuron at
/// either end, is never deleted). Every neuron and bias is untouched, the remaining
/// synapses keep their order, and the memetic record is dropped, as every
/// changing compaction drops it.
pub fn delete_smooth_synapse(
    creature: &CreatureExport,
    deletion: &SmoothSynapseDeletion,
    tags: &CompactionTags,
) -> Option<CreatureExport> {
    let mut matches = creature.synapses.iter().enumerate().filter(|(_, s)| {
        untyped(s) && s.from_uuid == deletion.key.from_uuid && s.to_uuid == deletion.key.to_uuid
    });
    let (index, synapse) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let frozen_neurons = frozen_neuron_set(creature, tags);
    if !is_eligible(&build_index(creature), synapse, tags, &frozen_neurons) {
        return None;
    }
    let mut result = creature.clone();
    result.synapses.remove(index);
    result.memetic = None;
    Some(result)
}

/// The result of [`score_smooth_synapse_deletions`].
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothDeletionReport {
    /// The best creature found; a clone of the input when nothing was accepted.
    pub creature: CreatureExport,
    /// [`CompactOutcome::Changed`] when at least one deletion was accepted.
    pub outcome: CompactOutcome,
    /// The score of the creature as given.
    pub baseline: CandidateScore,
    /// The score of the returned creature; the baseline on a no-op.
    pub best: CandidateScore,
    /// The deleted synapses, in acceptance order.
    pub accepted: Vec<SynapseKey>,
    /// How many deletions were proposed.
    pub candidates: usize,
    /// How many trials were scored, the baseline excluded.
    pub candidate_scores: usize,
}

/// Why [`score_smooth_synapse_deletions`] returned no creature.
#[derive(Debug)]
pub enum SmoothDeletionScoreError<E> {
    /// The proposal was refused.
    Proposal(SmoothDeletionError),
    /// The deadline, the scorer or a score was refused.
    Score(ScoreVerifiedError<E>),
}

impl<E: fmt::Display> fmt::Display for SmoothDeletionScoreError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Proposal(e) => write!(f, "Smooth deletion proposal failed: {e}"),
            Self::Score(e) => write!(f, "Smooth deletion scoring failed: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for SmoothDeletionScoreError<E> {}

/// Try each proposed deletion one at a time, keeping it only when the caller's
/// scorer says the creature got strictly better.
///
/// The baseline is the creature as given. Each trial is the **current**
/// creature minus one synapse and is compared with the current creature's
/// score, so a rejected candidate drops only itself. A candidate whose
/// eligibility an earlier acceptance removed (for example its destination is
/// left with one inward synapse) is skipped without a score. `expired` is
/// polled before every scorer call; once `true` the driver refuses with
/// [`CompactError::DeadlineExceeded`](crate::compact_creature::CompactError::DeadlineExceeded). The memetic record is dropped on a
/// [`CompactOutcome::Changed`] result and kept on a no-op.
///
/// On any error the caller's `tags` are untouched; on a change they are
/// narrowed to what the result still contains.
///
/// # Errors
///
/// [`SmoothDeletionScoreError::Proposal`] for a refused proposal;
/// [`SmoothDeletionScoreError::Score`] for an expired deadline, a scorer
/// failure, a non-finite score or an out-of-sample mismatch.
pub fn score_smooth_synapse_deletions<E>(
    creature: &CreatureExport,
    source_ranges: &[SourceRange],
    tags: &mut CompactionTags,
    mut scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    mut expired: impl FnMut() -> bool,
) -> Result<SmoothDeletionReport, SmoothDeletionScoreError<E>> {
    use SmoothDeletionScoreError::{Proposal, Score};

    let proposals =
        propose_smooth_synapse_deletions(creature, source_ranges, tags).map_err(Proposal)?;

    let baseline = score_trial(creature, 0, &mut scorer, &mut expired).map_err(Score)?;
    let mut current = creature.clone();
    let mut best = baseline;
    let mut accepted: Vec<SynapseKey> = Vec::new();
    let mut candidate_scores = 0usize;

    for proposal in &proposals {
        let Some(trial) = delete_smooth_synapse(&current, proposal, tags) else {
            continue;
        };
        let score =
            score_trial(&trial, candidate_scores, &mut scorer, &mut expired).map_err(Score)?;
        candidate_scores += 1;
        if improves(score, best).map_err(Score)? {
            current = trial;
            best = score;
            accepted.push(proposal.key.clone());
        }
    }

    let candidates = proposals.len();
    if accepted.is_empty() {
        return Ok(SmoothDeletionReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            baseline,
            best: baseline,
            accepted,
            candidates,
            candidate_scores,
        });
    }
    tags.retain_for(&current);
    Ok(SmoothDeletionReport {
        creature: current,
        outcome: CompactOutcome::Changed,
        baseline,
        best,
        accepted,
        candidates,
        candidate_scores,
    })
}
