//! The operators that add one connection.

use std::cmp::Reverse;

use super::graph::{Edge, Graph};
use super::serial_run::serial_runs;
use super::{MutationError, MutationOperator, MutationOptions, draw, pick};
use crate::creature::{is_if_squash, parse_squash_name};
use crate::creature_load::MAX_WEIGHT_BIAS;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// How often [`Graph::new_connection`] guesses before it lists every choice.
const GUESSES: usize = 20;
/// The unit a new weight is a multiple of, and the least it can be.
const PLANK: f64 = 0.000_000_1;

impl Graph<'_> {
    /// The neurons a self-connection can be added to.
    ///
    /// Not an aggregate that takes none: NEAT-AI's repair removes it again.
    pub(super) fn self_connectable(&self, in_focus: &[bool]) -> Vec<Edge> {
        if self.structure.forward_only {
            return Vec::new();
        }
        (self.structure.input..self.size)
            .filter(|&index| in_focus[index] && self.takes_edges(index) && !self.is_output(index))
            .filter(|&index| !self.connects(index, index))
            .filter(|&index| {
                let squash = self.neuron(index).squash.as_deref().map(parse_squash_name);
                !matches!(
                    squash,
                    Some(Ok(SquashType::If
                        | SquashType::Minimum
                        | SquashType::Maximum))
                )
            })
            .map(|index| (index, index))
            .collect()
    }

    /// One of the connections that could run from an earlier neuron to a later
    /// one, neither an input and both in focus.
    pub(super) fn new_back_connection(
        &self,
        in_focus: &[bool],
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Edge>, MutationError> {
        let input = self.structure.input;
        let sources = |to| input..self.first_output().min(to);
        choose(random, || {
            (input..self.size)
                .filter(|&to| in_focus[to] && self.takes_edges(to))
                .flat_map(move |to| sources(to).map(move |from| (from, to)))
                .filter(|&(from, to)| in_focus[from] && !self.connects(from, to))
        })
    }

    /// One of the connections that could run from any neuron to a later one,
    /// with either end in focus.
    ///
    /// Without a focus it guesses first. Few of the possible connections are
    /// there, so a guess is nearly always right.
    pub(super) fn new_connection(
        &self,
        focus: Option<&[bool]>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Edge>, MutationError> {
        if focus.is_none() {
            let targets = self.structure.input..self.size;
            let targets: Vec<usize> = targets.filter(|&to| self.takes_edges(to)).collect();
            for _ in 0..GUESSES {
                let Some(&to) = pick(&targets, random)? else {
                    return Ok(None);
                };
                let from = (draw(random)? * to as f64) as usize;
                if !self.connects(from, to) {
                    return Ok(Some((from, to)));
                }
            }
        }
        let wanted = |from: usize, to: usize| focus.is_none_or(|focus| focus[from] || focus[to]);
        choose(random, || {
            (0..self.size)
                .flat_map(|from| {
                    let later = (from + 1).max(self.structure.input)..self.size;
                    later.map(move |to| (from, to))
                })
                .filter(|&(from, to)| {
                    self.takes_edges(to) && wanted(from, to) && !self.connects(from, to)
                })
        })
    }

    /// The best connection around a serial run of at least `least` hidden
    /// neurons: from its first, to a later neuron that its last feeds.
    ///
    /// The longest run is best, then the deepest. One with both ends in focus
    /// comes first, whatever its run.
    pub(super) fn best_bypass(&self, focus: Option<&[bool]>, least: usize) -> Option<Edge> {
        let mut found = Vec::new();
        for run in serial_runs(self) {
            let members = &run.members;
            let &[entry, .., exit] = &members[..] else {
                continue;
            };
            if members.len() < least {
                continue;
            }
            for to in self.fed_by(exit) {
                let around = to > exit && to > entry && !members.contains(&to);
                if around && self.takes_edges(to) && !self.connects(entry, to) {
                    let in_focus = focus.is_some_and(|focus| focus[entry] && focus[to]);
                    let rank = Reverse((in_focus, members.len(), run.end_depth));
                    found.push((rank, entry, to));
                }
            }
        }
        let best = found.into_iter().min();
        best.map(|(_, entry, to)| (entry, to))
    }

    /// Whether a connection may be added to `index`. A frozen neuron keeps the
    /// ones it has.
    fn takes_edges(&self, index: usize) -> bool {
        !self.is_source_only(index) && !self.neuron(index).is_frozen()
    }

    /// The role a new connection to `index` plays: one of an `IF`'s three.
    pub(super) fn new_role(
        &self,
        index: usize,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<SynapseType, MutationError> {
        const ROLES: [SynapseType; 3] = [
            SynapseType::Condition,
            SynapseType::Negative,
            SynapseType::Positive,
        ];
        if !is_if_squash(self.neuron(index).squash.as_deref()) {
            return Ok(SynapseType::Standard);
        }
        Ok(ROLES[(draw(random)? * 3.0) as usize])
    }
}

/// One of what `candidates` lists. It is run through twice and never stored,
/// because a large creature has millions of places for a connection.
fn choose<I: Iterator<Item = Edge>>(
    random: &mut dyn FnMut() -> f64,
    candidates: impl Fn() -> I,
) -> Result<Option<Edge>, MutationError> {
    let count = candidates().count();
    if count == 0 {
        return Ok(None);
    }
    let place = (draw(random)? * count as f64) as usize;
    Ok(candidates().nth(place))
}

/// A weight between plus and minus half of `scale`, never zero.
pub(super) fn random_weight(
    scale: f64,
    random: &mut dyn FnMut() -> f64,
) -> Result<f64, MutationError> {
    let raw = draw(random)? * scale - scale / 2.0;
    let weight = (raw / PLANK).abs().round().max(1.0) * PLANK;
    Ok(weight
        .copysign(raw)
        .clamp(-MAX_WEIGHT_BIAS, MAX_WEIGHT_BIAS))
}

impl MutationOptions {
    /// Only the two operators NEAT-AI scales are scaled.
    pub(super) fn weight_scale(&self, operator: MutationOperator) -> f64 {
        match operator {
            MutationOperator::AddConnection | MutationOperator::AddSkipConnection => {
                self.structural_weight_scale
            }
            _ => 1.0,
        }
    }

    pub(super) fn check(&self) -> Result<(), MutationError> {
        let scale = self.structural_weight_scale;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(MutationError::BadOption(format!(
                "structuralWeightScale must be a finite number greater than zero, was {scale}"
            )));
        }
        if self.skip_min_run_length < 2 {
            return Err(MutationError::BadOption(format!(
                "skipMinRunLength must be at least 2, was {}",
                self.skip_min_run_length
            )));
        }
        Ok(())
    }
}
