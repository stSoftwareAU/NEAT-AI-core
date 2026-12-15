//! Drop a MINIMUM or MAXIMUM input that never changes the aggregate (Issue #902).
//!
//! A MINIMUM neuron returns its smallest weighted input, so an input whose
//! product can never be the smallest contributes nothing. When bounds on every
//! product are known, such an input can be removed.
//!
//! # Soundness
//!
//! Each product is `activation * weight` rounded to `f32`. Rounding is monotone,
//! so the `f32` products of a bound's two endpoints bound every `f32` product in
//! between. A NaN product never wins the `<` / `>` comparison, and a source with
//! no known bound is treated as unbounded, so it never drops and never
//! dominates. For MINIMUM, the kept input `k` has the smallest upper bound `h`;
//! every dropped input has a lower bound above `h` (or equal to a nonzero `h`),
//! so it can never undercut `k`, and the aggregate value is unchanged bit for
//! bit. A tie at zero is kept because the two zeros could differ in sign.
//! MAXIMUM is the mirror. The input `k` is never dropped, so one always stays.
//!
//! Bounds come from the squash profile and constant neurons (exact for every
//! input) and from caller [`ObservedRange`]s (true only on the caller's corpus).
//! A candidate that used any caller range or trace is [`corpus_dependent`], and
//! one whose Safe compaction rewrote anything may differ by rounding; either
//! way [`requires_scoring`] is true and the candidate must go through
//! [`score_dominated_aggregate_inputs`]. Only a drop proven by profile and
//! constant bounds alone that leaves compaction nothing to do is exact on its
//! own, and it is still not part of the Safe pipeline.
//!
//! # Trace route
//!
//! The caller may instead prove a drop with a full pass: an [`AggregateTrace`]
//! lists, for one MINIMUM or MAXIMUM neuron, the value each inbound source read
//! on every record of the caller's corpus. Core simulates the forward pass in
//! `f32` (`value * (weight as f32)`, the first strictly smaller or larger
//! product wins, the empty sentinel leaves the bias alone) and removes an input
//! only when, on every record, the aggregate of the remaining inputs is
//! bit-identical to the aggregate of the full original set. Ties, signed zero
//! and NaN are decided by the real comparison, not by a rule. The last input is
//! never removed. A trace drop is always corpus-dependent: it is exact only on
//! the records traced, so the trace must cover every record the scorer uses.
//! Core never scans a corpus. The bounds route runs first on each neuron, then
//! the trace route over the inputs that remain.
//!
//! [`corpus_dependent`]: AggregateDominanceDrop::corpus_dependent
//! [`requires_scoring`]: AggregateDominanceDrop::requires_scoring

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::compact_creature::{
    CompactError, CompactMode, CompactOptions, CompactOutcome, CompactRule, compact_creature_until,
};
use crate::compact_observed_range::{
    ObservedRange, ObservedRangeError, activation_bound, listed_positions, validate_observed_ranges,
};
use crate::compact_score_verified::{CandidateScore, ScoreVerifiedError, improves, score_trial};
use crate::creature::{CreatureExport, compile_creature, parse_squash_name};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::squash::SquashType;

/// One dropped aggregate input.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedAggregateInput {
    /// Source of the removed synapse.
    pub from_uuid: String,
    /// The MINIMUM or MAXIMUM neuron it fed.
    pub to_uuid: String,
    /// `from_uuid` of the kept input that proves a bounds drop; `None` for a trace drop.
    pub dominated_by: Option<String>,
    /// Whether the drop rests on caller evidence (a trace, or a caller range in the bound).
    pub corpus_dependent: bool,
}

/// The source activations one MINIMUM or MAXIMUM neuron read on every record of the caller's corpus.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateTrace {
    /// The MINIMUM or MAXIMUM neuron.
    pub target: String,
    /// The `from_uuid` of every inbound synapse of `target`, each exactly once, in any order.
    pub sources: Vec<String>,
    /// One row per record: the value read from each source, in `sources` order.
    pub records: Vec<Vec<f32>>,
}

/// A candidate with the aggregate inputs removed.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateDominanceDrop {
    /// The candidate, or a clone of the input when nothing dropped.
    pub creature: CreatureExport,
    /// Every dropped input, in creature order.
    pub dropped: Vec<DroppedAggregateInput>,
    /// Every compaction rule that changed the candidate after the drop, in order.
    ///
    /// Safe compaction is not exact on every record: the identity-chain fold and
    /// the constant rewrites may move an `f32` term by an ulp even where the
    /// drop itself is exact, and they also act on structure unrelated to the
    /// drop. Any entry here therefore makes [`requires_scoring`] true.
    ///
    /// [`requires_scoring`]: AggregateDominanceDrop::requires_scoring
    pub compaction: Vec<CompactRule>,
}

impl AggregateDominanceDrop {
    /// Whether any input was dropped.
    pub fn changed(&self) -> bool {
        !self.dropped.is_empty()
    }

    /// Whether any drop used a caller range or trace, so only the caller's corpus vouches for it.
    pub fn corpus_dependent(&self) -> bool {
        self.dropped.iter().any(|d| d.corpus_dependent)
    }

    /// Whether the candidate may predict differently from the input, so it must
    /// go through [`score_dominated_aggregate_inputs`] before it is kept.
    ///
    /// True when a drop is [`corpus_dependent`](Self::corpus_dependent) or when
    /// Safe compaction rewrote anything after the drop (see
    /// [`compaction`](Self::compaction)). Only a candidate that drops
    /// profile-proven inputs and needs no compaction is exact on its own.
    pub fn requires_scoring(&self) -> bool {
        self.changed() && (self.corpus_dependent() || !self.compaction.is_empty())
    }
}

/// Why a dominance drop was refused.
#[derive(Debug)]
pub enum AggregateDominanceError {
    /// The creature does not compile.
    InvalidCreature(String),
    /// A range was refused.
    Range(ObservedRangeError),
    /// A trace was refused; the message names the target uuid.
    Trace(String),
    /// Safe compaction of the candidate failed.
    Compact(CompactError),
    /// The candidate would break the frozen-topology contract (Issue #964): a
    /// frozen synapse, or a synapse touching a frozen neuron, was dropped.
    /// Nothing was returned.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for AggregateDominanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::Range(e) => write!(f, "{e}"),
            Self::Trace(message) => write!(f, "invalid trace: {message}"),
            Self::Compact(e) => write!(f, "compaction failed: {e}"),
            Self::FrozenTopology(e) => {
                write!(f, "dominance drop would break the frozen topology: {e}")
            }
        }
    }
}

impl std::error::Error for AggregateDominanceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(e) => Some(e),
            _ => None,
        }
    }
}

/// A product bound plus whether it relied on a caller range.
#[derive(Clone, Copy)]
struct Product {
    lo: f32,
    hi: f32,
    observed: bool,
}

fn product_bound(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    source: &str,
    backward: bool,
    weight: f64,
) -> Product {
    let observed = ranges.iter().any(|r| r.uuid == source);
    let unbounded = Product {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        observed,
    };
    let Some((a, b)) = activation_bound(creature, ranges, source, backward) else {
        return unbounded;
    };
    let w = weight as f32;
    let (p1, p2) = (a * w, b * w);
    if p1.is_nan() || p2.is_nan() {
        return unbounded;
    }
    Product {
        lo: p1.min(p2),
        hi: p1.max(p2),
        observed,
    }
}

/// The selected product of a MINIMUM (`is_min`) or MAXIMUM, or `None` when the
/// forward pass would still hold its sentinel and return the bias alone.
fn aggregate(is_min: bool, products: impl Iterator<Item = f32>) -> Option<f32> {
    let sentinel = if is_min {
        f32::INFINITY
    } else {
        f32::NEG_INFINITY
    };
    let mut best = sentinel;
    for p in products {
        if (is_min && p < best) || (!is_min && p > best) {
            best = p;
        }
    }
    (best != sentinel).then_some(best)
}

fn same_aggregate(a: Option<f32>, b: Option<f32>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

/// Refuse any trace that does not describe a listed MINIMUM or MAXIMUM neuron
/// completely; returns the trace for each target.
fn validate_traces<'a>(
    creature: &CreatureExport,
    traces: &'a [AggregateTrace],
) -> Result<HashMap<&'a str, &'a AggregateTrace>, AggregateDominanceError> {
    let refuse =
        |target: &str, why: &str| Err(AggregateDominanceError::Trace(format!("{target}: {why}")));
    let mut by_target: HashMap<&str, &AggregateTrace> = HashMap::new();
    for trace in traces {
        let target = trace.target.as_str();
        let is_aggregate = creature.neurons.iter().any(|n| {
            n.uuid == target
                && n.neuron_type != "constant"
                && matches!(
                    n.squash.as_deref().map(parse_squash_name),
                    Some(Ok(SquashType::Minimum | SquashType::Maximum))
                )
        });
        if !is_aggregate {
            return refuse(
                target,
                "not a listed non-constant MINIMUM or MAXIMUM neuron",
            );
        }
        if by_target.insert(target, trace).is_some() {
            return refuse(target, "traced more than once");
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for source in &trace.sources {
            if !seen.insert(source.as_str()) {
                return refuse(target, &format!("source {source} listed more than once"));
            }
        }
        let inbound: HashSet<&str> = creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == target)
            .map(|s| s.from_uuid.as_str())
            .collect();
        if seen != inbound {
            return refuse(
                target,
                "sources are not exactly the inbound synapse sources",
            );
        }
        if trace.records.is_empty() {
            return refuse(target, "no records");
        }
        if let Some(n) = trace
            .records
            .iter()
            .position(|r| r.len() != trace.sources.len())
        {
            return refuse(
                target,
                &format!("record {n} does not have one value per source"),
            );
        }
    }
    Ok(by_target)
}

/// Positions in `inputs` that a trace proves removable, in synapse order.
/// `remaining` holds the positions the bounds route left.
fn trace_drops(
    creature: &CreatureExport,
    inputs: &[(usize, Product)],
    remaining: &[usize],
    is_min: bool,
    trace: &AggregateTrace,
) -> Vec<usize> {
    let column = |index: usize| {
        let from = creature.synapses[index].from_uuid.as_str();
        trace.sources.iter().position(|s| s == from).unwrap_or(0)
    };
    // products[r][n] is input n's f32 product on record r.
    let products: Vec<Vec<f32>> = trace
        .records
        .iter()
        .map(|row| {
            inputs
                .iter()
                .map(|(index, _)| row[column(*index)] * (creature.synapses[*index].weight as f32))
                .collect()
        })
        .collect();
    let full: Vec<Option<f32>> = products
        .iter()
        .map(|row| aggregate(is_min, row.iter().copied()))
        .collect();
    let mut kept: Vec<usize> = remaining.to_vec();
    let mut dropped = Vec::new();
    for &candidate in remaining {
        if kept.len() < 2 {
            break;
        }
        let holds = products.iter().zip(&full).all(|(row, original)| {
            let without = kept.iter().filter(|&&n| n != candidate).map(|&n| row[n]);
            same_aggregate(aggregate(is_min, without), *original)
        });
        if holds {
            kept.retain(|&n| n != candidate);
            dropped.push(candidate);
        }
    }
    dropped
}

fn build_drop(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    traces: &[AggregateTrace],
) -> Result<(CreatureExport, Vec<DroppedAggregateInput>), AggregateDominanceError> {
    validate_observed_ranges(creature, ranges).map_err(AggregateDominanceError::Range)?;
    compile_creature(creature)
        .map_err(|error| AggregateDominanceError::InvalidCreature(error.to_string()))?;
    let traced = validate_traces(creature, traces)?;

    let positions = listed_positions(creature);
    let mut removed: HashSet<usize> = HashSet::new();
    let mut dropped: Vec<(usize, DroppedAggregateInput)> = Vec::new();

    for (target_pos, neuron) in creature.neurons.iter().enumerate() {
        if neuron.neuron_type == "constant" {
            continue;
        }
        let squash = match neuron.squash.as_deref().map(parse_squash_name) {
            Some(Ok(s)) => s,
            _ => continue,
        };
        let is_min = match squash {
            SquashType::Minimum => true,
            SquashType::Maximum => false,
            _ => continue,
        };
        let inputs: Vec<(usize, Product)> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.to_uuid == neuron.uuid)
            .map(|(i, s)| {
                let backward = positions
                    .get(s.from_uuid.as_str())
                    .is_some_and(|&p| p >= target_pos);
                (
                    i,
                    product_bound(creature, ranges, &s.from_uuid, backward, s.weight),
                )
            })
            .collect();
        if inputs.len() < 2 {
            continue;
        }
        // The kept input: smallest upper bound (MINIMUM) or largest lower bound (MAXIMUM).
        let mut keeper = 0;
        for (n, (_, p)) in inputs.iter().enumerate() {
            let better = if is_min {
                p.hi < inputs[keeper].1.hi
            } else {
                p.lo > inputs[keeper].1.lo
            };
            if better {
                keeper = n;
            }
        }
        let (keeper_index, kp) = inputs[keeper];
        let edge = if is_min { kp.hi } else { kp.lo };
        let mut remaining: Vec<usize> = Vec::new();
        for (n, (index, p)) in inputs.iter().enumerate() {
            if n == keeper {
                remaining.push(n);
                continue;
            }
            let drops = if is_min {
                p.lo > edge || (p.lo == edge && edge != 0.0)
            } else {
                p.hi < edge || (p.hi == edge && edge != 0.0)
            };
            if drops {
                removed.insert(*index);
                dropped.push((
                    *index,
                    DroppedAggregateInput {
                        from_uuid: creature.synapses[*index].from_uuid.clone(),
                        to_uuid: neuron.uuid.clone(),
                        dominated_by: Some(creature.synapses[keeper_index].from_uuid.clone()),
                        corpus_dependent: p.observed || kp.observed,
                    },
                ));
            } else {
                remaining.push(n);
            }
        }
        if let Some(trace) = traced.get(neuron.uuid.as_str()) {
            for n in trace_drops(creature, &inputs, &remaining, is_min, trace) {
                let index = inputs[n].0;
                removed.insert(index);
                dropped.push((
                    index,
                    DroppedAggregateInput {
                        from_uuid: creature.synapses[index].from_uuid.clone(),
                        to_uuid: neuron.uuid.clone(),
                        dominated_by: None,
                        corpus_dependent: true,
                    },
                ));
            }
        }
    }

    if removed.is_empty() {
        return Ok((creature.clone(), Vec::new()));
    }
    dropped.sort_by_key(|(index, _)| *index);
    let mut candidate = creature.clone();
    candidate.synapses = creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(i))
        .map(|(_, s)| s.clone())
        .collect();
    // Removals invalidate the memetic record, as `score_verified_prune` does.
    candidate.memetic = None;
    Ok((candidate, dropped.into_iter().map(|(_, d)| d).collect()))
}

fn drop_until(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    traces: &[AggregateTrace],
    feedback_loop: bool,
    expired: impl FnMut() -> bool,
) -> Result<AggregateDominanceDrop, AggregateDominanceError> {
    let (candidate, dropped) = build_drop(creature, ranges, traces)?;
    if dropped.is_empty() {
        return Ok(AggregateDominanceDrop {
            creature: candidate,
            dropped,
            compaction: Vec::new(),
        });
    }
    let options = CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop,
    };
    let report = compact_creature_until(&candidate, &options, expired)
        .map_err(AggregateDominanceError::Compact)?;
    // The drop is not part of compaction, so nothing narrowed it: refuse a
    // result (drop plus Safe compaction) that breaks a frozen mark.
    check_frozen_topology(creature, &report.creature)
        .map_err(AggregateDominanceError::FrozenTopology)?;
    Ok(AggregateDominanceDrop {
        creature: report.creature,
        dropped,
        compaction: report.steps.iter().map(|step| step.rule).collect(),
    })
}

/// Drop every MINIMUM or MAXIMUM input that a product bound or an
/// [`AggregateTrace`] proves can never set the aggregate, then run Safe
/// compaction to remove what the drop orphans.
///
/// Per neuron the bounds route runs first, then the trace route over the inputs
/// that remain: an input goes only if, on every traced record, the aggregate of
/// the other kept inputs is bit-identical to the original aggregate. A refused
/// trace is [`AggregateDominanceError::Trace`]. The trace must list every
/// inbound source and every record of the scorer's corpus.
///
/// With no drop the creature is returned unchanged and compaction is not run.
/// A drop that would remove a frozen synapse, or one touching a frozen neuron,
/// or any other change that breaks the frozen-topology contract (checked on the
/// result after compaction), is [`AggregateDominanceError::FrozenTopology`]
/// and nothing is returned (Issue #964). Keep the result without scoring only when
/// [`AggregateDominanceDrop::requires_scoring`] is false: a corpus-dependent
/// drop, or any compaction rewrite after the drop, can change predictions.
pub fn drop_dominated_aggregate_inputs(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    traces: &[AggregateTrace],
    feedback_loop: bool,
) -> Result<AggregateDominanceDrop, AggregateDominanceError> {
    drop_until(creature, ranges, traces, feedback_loop, || false)
}

/// What [`score_dominated_aggregate_inputs`] decided.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateDominanceReport {
    /// The candidate when accepted, otherwise a clone of the input.
    pub creature: CreatureExport,
    /// [`CompactOutcome::Changed`] only when the candidate scored strictly higher.
    pub outcome: CompactOutcome,
    /// The score of the creature as given.
    pub baseline: CandidateScore,
    /// The candidate's score; `None` when nothing dropped.
    pub candidate: Option<CandidateScore>,
    /// The dropped inputs; empty unless the candidate was accepted.
    pub dropped: Vec<DroppedAggregateInput>,
}

/// Why [`score_dominated_aggregate_inputs`] returned no creature.
#[derive(Debug)]
pub enum AggregateDominanceScoreError<E> {
    /// The ranges, traces, creature, compaction or frozen topology refused it.
    Dominance(AggregateDominanceError),
    /// The deadline, the scorer or a score was refused.
    Score(ScoreVerifiedError<E>),
}

impl<E: fmt::Display> fmt::Display for AggregateDominanceScoreError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dominance(e) => write!(f, "Aggregate dominance refused: {e}"),
            Self::Score(e) => write!(f, "Aggregate dominance scoring failed: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for AggregateDominanceScoreError<E> {}

/// Drop dominated aggregate inputs and keep the candidate only when the
/// caller's paired scorer says it is strictly better (Issue #902).
///
/// Mirrors [`score_observed_constants`](crate::score_observed_constants): the
/// creature as given is scored first, then the candidate, which is kept only on
/// a strictly higher score with no lower out-of-sample score. When nothing
/// drops, only the baseline is scored. `expired` is polled during compaction and
/// before each score.
pub fn score_dominated_aggregate_inputs<E>(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    traces: &[AggregateTrace],
    feedback_loop: bool,
    mut scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    mut expired: impl FnMut() -> bool,
) -> Result<AggregateDominanceReport, AggregateDominanceScoreError<E>> {
    use AggregateDominanceScoreError::{Dominance, Score};

    let drop =
        drop_until(creature, ranges, traces, feedback_loop, &mut expired).map_err(Dominance)?;
    let baseline = score_trial(creature, 0, &mut scorer, &mut expired).map_err(Score)?;
    if !drop.changed() {
        return Ok(AggregateDominanceReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            baseline,
            candidate: None,
            dropped: Vec::new(),
        });
    }
    let candidate = score_trial(&drop.creature, 1, &mut scorer, &mut expired).map_err(Score)?;
    let accepted = improves(candidate, baseline).map_err(Score)?;
    Ok(AggregateDominanceReport {
        creature: if accepted {
            drop.creature
        } else {
            creature.clone()
        },
        outcome: if accepted {
            CompactOutcome::Changed
        } else {
            CompactOutcome::NoOp
        },
        baseline,
        candidate: Some(candidate),
        dropped: if accepted { drop.dropped } else { Vec::new() },
    })
}
