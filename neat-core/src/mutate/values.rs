//! The operators that change one number: a weight or a bias.

use serde::Deserialize;

use super::find::Find;
use super::graph::resolve;
use super::{Mutation, MutationError, draw};
use crate::creature::{CreatureExport, SynapseExport, parse_synapse_type};
use crate::creature_load::MAX_WEIGHT_BIAS;
use crate::creature_type::Creature;
use crate::magnitude_outlier_repair::{pick_outlier, shrink_outlier};

/// How often [`modify_weight`] tries for a weight that differs.
const TRIES: usize = 8;
/// How much of the time a value beyond its limit is walked back towards it
/// (NEAT-AI#4306), rather than changed as any other.
const OUTLIER_SHARE: f64 = 0.5;

/// What holds a weight or a bias down as it changes. The wire names are
/// NEAT-AI's own, less the kind of value.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
#[non_exhaustive]
pub struct Regularisation {
    /// Whether any of the rest applies.
    pub enabled: bool,
    /// How far from zero a value may go. `None` is any distance.
    pub max_absolute: Option<f64>,
    /// How far one change may take it. `None` is any distance.
    pub max_change: Option<f64>,
    /// How much of a change is a pull towards zero: 0 is none, 1 is all of it.
    pub l2_strength: f64,
    /// Whether a change is scaled by `small_change_scale`.
    pub prefer_small_changes: bool,
    /// What a change is multiplied by.
    pub small_change_scale: f64,
}

impl Default for Regularisation {
    fn default() -> Self {
        Self {
            enabled: true,
            max_absolute: Some(100.0),
            max_change: Some(10.0),
            l2_strength: 0.1,
            prefer_small_changes: true,
            small_change_scale: 0.5,
        }
    }
}

impl Regularisation {
    pub(super) fn check(&self, name: &str) -> Result<(), MutationError> {
        for (field, value, least) in [
            ("maxAbsolute", self.max_absolute, f64::MIN_POSITIVE),
            ("maxChange", self.max_change, 0.0),
            ("smallChangeScale", Some(self.small_change_scale), 0.0),
        ] {
            if value.is_some_and(|value| !(least..=f64::MAX).contains(&value)) {
                let rule = if least > 0.0 {
                    "greater than zero"
                } else {
                    "of zero or more"
                };
                return Err(MutationError::BadOption(format!(
                    "{name}.{field} must be a finite number {rule}"
                )));
            }
        }
        if !(0.0..=1.0).contains(&self.l2_strength) {
            return Err(MutationError::BadOption(format!(
                "{name}.l2Strength must be between 0 and 1, was {}",
                self.l2_strength
            )));
        }
        Ok(())
    }

    /// The limit a value may already be beyond.
    fn limit(&self) -> Option<f64> {
        self.max_absolute.filter(|_| self.enabled)
    }

    /// One random step from `value`.
    fn step(&self, value: f64, random: &mut dyn FnMut() -> f64) -> Result<f64, MutationError> {
        // A value of 340 changes by up to 100, and one below 10 by up to 1.
        let size = value.abs().max(1.0);
        let mut quantum = 10_f64.powi(size.log10().floor() as i32);
        if self.enabled && self.prefer_small_changes {
            quantum *= self.small_change_scale;
        }
        let mut change = (draw(random)? * 2.0 - 1.0) * quantum;
        let mut limit = MAX_WEIGHT_BIAS;
        if self.enabled {
            if self.l2_strength > 0.0 {
                let pull = -value * self.l2_strength * draw(random)?;
                change = change * (1.0 - self.l2_strength) + pull * self.l2_strength;
            }
            if let Some(most) = self.max_change {
                change = change.clamp(-most, most);
            }
            limit = limit.min(self.max_absolute.unwrap_or(limit));
        }
        Ok((value + change).clamp(-limit, limit))
    }

    /// The place among `values` of one beyond the limit, and what it becomes a
    /// decade nearer.
    ///
    /// `None` half the time, and always, without a draw, when none is beyond it.
    fn walk_back(
        &self,
        values: impl Iterator<Item = (usize, f64)>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<(usize, f64)>, MutationError> {
        let Some(limit) = self.limit() else {
            return Ok(None);
        };
        let (places, beyond): (Vec<usize>, Vec<f64>) =
            values.filter(|(_, value)| value.abs() > limit).unzip();
        if beyond.is_empty() || draw(random)? >= OUTLIER_SHARE {
            return Ok(None);
        }
        let refused = |error| MutationError::BadOption(format!("{error}"));
        let chosen = pick_outlier(&beyond, limit, draw(random)?).map_err(refused)?;
        let nearer = shrink_outlier(beyond[chosen], limit).map_err(refused)?;
        Ok(Some((places[chosen], nearer)))
    }
}

impl Creature {
    /// Give a connection that is not frozen a new weight, one that a neuron in
    /// `focus` hears or feeds.
    pub(super) fn modify_weight(
        &mut self,
        focus: Option<&[String]>,
        rules: &Regularisation,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let synapses = &self.structure().synapses;
        let mut rows = match focus {
            None => (0..synapses.len()).collect(),
            Some(names) => touching(self.structure(), names)?,
        };
        rows.retain(|&row| !synapses[row].is_frozen());
        if rows.is_empty() {
            return Ok(None);
        }
        let weights = rows.iter().map(|&row| (row, synapses[row].weight));
        let mut change = rules.walk_back(weights, random)?;
        for _ in 0..TRIES {
            if change.is_some() {
                break;
            }
            let row = rows[(draw(random)? * rows.len() as f64) as usize];
            let weight = rules.step(synapses[row].weight, random)?;
            change = (weight != synapses[row].weight).then_some((row, weight));
        }
        let Some((row, weight)) = change else {
            return Ok(None);
        };
        let SynapseExport {
            from_uuid, to_uuid, ..
        } = synapses[row].clone();
        let role = parse_synapse_type(synapses[row].synapse_type.as_deref());
        self.set_weight(&from_uuid, &to_uuid, role, weight)
            .map_err(MutationError::Refused)?;
        Ok(Some(self.changed_at(to_uuid)))
    }

    /// Give a neuron a new bias.
    pub(super) fn modify_bias(
        &mut self,
        focus: Option<&[String]>,
        rules: &Regularisation,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let find = Find::new(self.structure(), focus)?;
        let biases = find
            .in_focus()
            .map(|index| (index, find.neuron(index).bias));
        let mut change = rules.walk_back(biases, random)?;
        if change.is_none()
            && let Some(index) = find.guess(find.not_inputs(), random)?
        {
            let bias = find.neuron(index).bias;
            let new = rules.step(bias, random)?;
            change = (new != bias).then_some((index, new));
        }
        let Some((index, bias)) = change else {
            return Ok(None);
        };
        let uuid = find.neuron(index).uuid.clone();
        self.set_bias(&uuid, bias).map_err(MutationError::Refused)?;
        Ok(Some(self.changed_at(uuid)))
    }
}

/// The synapses of the named neurons: for each in turn what it feeds, and then
/// what it hears.
fn touching(structure: &CreatureExport, names: &[String]) -> Result<Vec<usize>, MutationError> {
    resolve(structure, names)?;
    let synapses = &structure.synapses;
    let mut rows = Vec::new();
    for name in names {
        let numbered = || synapses.iter().enumerate();
        rows.extend(numbered().filter(|(_, s)| s.from_uuid == *name));
        rows.extend(numbered().filter(|(_, s)| s.to_uuid == *name));
    }
    let mut seen = vec![false; synapses.len()];
    let rows = rows.into_iter().map(|(row, _)| row);
    Ok(rows
        .filter(|&row| !std::mem::replace(&mut seen[row], true))
        .collect())
}
