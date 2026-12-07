//! Row-only application of caller-supplied discovery removal remedies.
//!
//! This operation neither removes structure nor validates a whole creature:
//! coordinated replay may hold an incomplete graph. It preserves the legacy
//! first-row lookup, encounter order and f64 sum-then-multiply arithmetic.

use std::collections::HashMap;

use crate::magnitude_penalty::MAX_SAFE_MAGNITUDE;

/// A caller-owned neuron row; absent biases are transported as zero.
#[derive(Debug, Clone, Copy)]
pub struct CompensationNeuron<'a> {
    /// Optional wire identity, distinct from an empty identity.
    pub uuid: Option<&'a str>,
    /// Current bias, including non-finite values.
    pub bias: f64,
}

/// A caller-owned synapse row; roles and other metadata remain with the caller.
#[derive(Debug, Clone, Copy)]
pub struct CompensationSynapse<'a> {
    /// Optional source identity.
    pub from_uuid: Option<&'a str>,
    /// Optional target identity.
    pub to_uuid: Option<&'a str>,
    /// Current weight, including non-finite values.
    pub weight: f64,
}

/// One measured constant contribution, applied in listing order.
#[derive(Debug, Clone, Copy)]
pub struct ConstantBiasDelta<'a> {
    /// Identity of the first matching neuron row to update.
    pub target_uuid: &'a str,
    /// Measured bias delta, without a finiteness restriction.
    pub delta: f64,
}

/// A measured correlated-survivor contribution.
#[derive(Debug, Clone, Copy)]
pub struct SurvivorWeightDelta<'a> {
    /// Source identity of the first matching edge.
    pub survivor_uuid: &'a str,
    /// Target identity of that edge.
    pub target_uuid: &'a str,
    /// Measured weight delta, without a finiteness restriction.
    pub delta: f64,
}

/// Which mutually exclusive remedy was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompensationMode {
    /// No supplied remedy; a caller may still request ordinary core pruning.
    None,
    /// A nonempty constant delta list takes precedence over redistribution.
    Constant,
    /// Redistribution, with an optional finite-mean bias fold first.
    Variance,
}

/// Destination and diagnostic context for one ordered write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompensationWriteKind {
    /// Mean fold into a neuron bias.
    MeanBias,
    /// Measured constant delta into a neuron bias.
    ConstantBias,
    /// Measured delta into a survivor synapse weight.
    SurvivorWeight,
}

/// A row assignment and its overflow telemetry, already decided by core.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompensationWrite {
    /// Row type and overflow context.
    pub kind: CompensationWriteKind,
    /// Original neuron/synapse row index; membership and metadata never change.
    pub index: usize,
    /// Arithmetic result before the finite-only magnitude clamp.
    pub raw: f64,
    /// Value to assign. NaN, infinities and signed zero remain representable.
    pub value: f64,
    /// Whether a finite out-of-range value was clamped.
    pub clamped: bool,
}

/// Ordered row assignments plus the existing missing-survivor warning signal.
#[derive(Debug, Clone, PartialEq)]
pub struct RemovalCompensation {
    /// Selected remedy, even when every nominated target is absent.
    pub mode: CompensationMode,
    /// Writes in legacy diagnostic order, including repeated constant targets.
    pub writes: Vec<CompensationWrite>,
    /// Redistribution was selected but its first matching edge was absent.
    pub missing_survivor: bool,
}

/// Apply measured removal remedies without removing or canonicalising any row.
///
/// Constant deltas take precedence when nonempty. Otherwise redistribution
/// folds a finite mean first: outgoing weights are summed in row order per
/// target, then multiplied once by the mean. Empty/self/missing mean targets
/// are skipped. Constant targets and survivor endpoints use exact identities,
/// including empty strings, and always select the first matching row.
pub fn apply_remove_neuron_compensation_rows(
    neurons: &[CompensationNeuron<'_>],
    synapses: &[CompensationSynapse<'_>],
    removed_uuid: &str,
    mean_activation: f64,
    constant_deltas: &[ConstantBiasDelta<'_>],
    redistribution: Option<SurvivorWeightDelta<'_>>,
) -> RemovalCompensation {
    let mut result = RemovalCompensation {
        mode: CompensationMode::None,
        writes: Vec::new(),
        missing_survivor: false,
    };
    if !constant_deltas.is_empty() {
        result.mode = CompensationMode::Constant;
        let mut biases: Vec<f64> = neurons.iter().map(|row| row.bias).collect();
        for folded in constant_deltas {
            if let Some(index) = neurons
                .iter()
                .position(|row| row.uuid == Some(folded.target_uuid))
            {
                let write = compensation_write(
                    CompensationWriteKind::ConstantBias,
                    index,
                    biases[index] + folded.delta,
                );
                biases[index] = write.value;
                result.writes.push(write);
            }
        }
        return result;
    }

    let Some(redistribution) = redistribution else {
        return result;
    };
    result.mode = CompensationMode::Variance;
    if mean_activation.is_finite() {
        let mut target_positions = HashMap::new();
        let mut sums: Vec<(&str, f64)> = Vec::new();
        for synapse in synapses {
            if synapse.from_uuid != Some(removed_uuid) {
                continue;
            }
            let Some(target) = synapse.to_uuid else {
                continue;
            };
            if target.is_empty() || target == removed_uuid {
                continue;
            }
            let index = *target_positions.entry(target).or_insert_with(|| {
                sums.push((target, 0.0));
                sums.len() - 1
            });
            sums[index].1 += synapse.weight;
        }
        for (target, weight_sum) in sums {
            if let Some(index) = neurons.iter().position(|row| row.uuid == Some(target)) {
                result.writes.push(compensation_write(
                    CompensationWriteKind::MeanBias,
                    index,
                    neurons[index].bias + (weight_sum * mean_activation),
                ));
            }
        }
    }
    if let Some(index) = synapses.iter().position(|row| {
        row.from_uuid == Some(redistribution.survivor_uuid)
            && row.to_uuid == Some(redistribution.target_uuid)
    }) {
        result.writes.push(compensation_write(
            CompensationWriteKind::SurvivorWeight,
            index,
            synapses[index].weight + redistribution.delta,
        ));
    } else {
        result.missing_survivor = true;
    }
    result
}

fn compensation_write(kind: CompensationWriteKind, index: usize, raw: f64) -> CompensationWrite {
    // Match the existing finite-only guard: infinities/NaN stay visible to
    // validators and do not increment the host's overflow telemetry.
    let clamped = raw.is_finite() && raw.abs() > MAX_SAFE_MAGNITUDE;
    let value = if clamped {
        raw.clamp(-MAX_SAFE_MAGNITUDE, MAX_SAFE_MAGNITUDE)
    } else {
        raw
    };
    CompensationWrite {
        kind,
        index,
        raw,
        value,
        clamped,
    }
}

#[cfg(test)]
#[path = "discovery_compensation_tests.rs"]
mod tests;
