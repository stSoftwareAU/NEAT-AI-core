//! Exact constant-condition IF collapse (Issue #779).
//!
//! Ports NEAT-AI `collapseConstantIf` (`src/compact/IfCollapse.ts`, pinned
//! revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`). An `IF` neuron picks
//! its branch from `condition = Σ weight · value` over its `condition`-role
//! inbound edges. When every condition source is constant, that selector is
//! fixed at compaction time, so the neuron is rewritten to an `IDENTITY` over
//! its taken branch:
//!
//! - `condition > 0` takes the positive branch; `condition <= 0` takes the
//!   negative branch, so exactly zero takes the negative one.
//! - Taken edges lose their role and become ordinary additive edges. Condition
//!   edges and the untaken branch's edges are dropped.
//! - The squash becomes `IDENTITY`. The bias is kept.
//!
//! Branch roles are read the way `IF.ts` reads them: `condition` and `negative`
//! are explicit, and every other edge, including an untyped one, is positive.
//! Constant values come from the same routine the constant fold uses. A
//! condition source without a constant value leaves the neuron untouched, and
//! so does an `IF` with no condition edge at all.
//!
//! Stranded constants are not removed here. A constant whose only edge was a
//! condition edge has no outbound edge any more, so the constant fold and
//! cleanup absorb it. `frozen` is not a field of [`CreatureExport`], so this
//! pass has nothing to skip on that account. The memetic record is dropped
//! only when something collapsed, as TypeScript's `delete memetic` does; an
//! unchanged creature comes back as it went in, memetic record included.

use std::collections::HashMap;

use crate::compact_constant_fold::constant_values;
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, parse_squash_name, parse_synapse_type,
};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// Result of collapsing constant-conditioned `IF` neurons.
#[derive(Debug, Clone, PartialEq)]
pub struct IfCollapse {
    /// The creature after the collapse. Equal to the input when nothing collapsed.
    pub creature: CreatureExport,
    /// `IF` neurons rewritten to `IDENTITY`.
    pub collapsed_ifs: usize,
    /// Synapses removed: the condition edges plus the untaken branch's edges.
    pub removed_synapses: usize,
}

impl IfCollapse {
    /// Whether any `IF` neuron was collapsed.
    pub fn changed(&self) -> bool {
        self.collapsed_ifs > 0
    }
}

/// Collapse every `IF` neuron whose condition inputs are all constant.
///
/// Constant values are computed once, over the input. Each `IF` is decided on
/// its own inbound edges, which no other `IF` shares, so the order the neurons
/// are visited in does not change the result.
pub fn collapse_constant_if(creature: &CreatureExport) -> IfCollapse {
    let values = constant_values(creature);

    let mut inbound: HashMap<&str, Vec<usize>> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        inbound
            .entry(synapse.to_uuid.as_str())
            .or_default()
            .push(index);
    }

    let mut next = creature.clone();
    let mut dropped = vec![false; creature.synapses.len()];
    let mut collapsed_ifs = 0;

    for (neuron_index, neuron) in creature.neurons.iter().enumerate() {
        if !is_if(neuron) {
            continue;
        }
        let ins: &[usize] = inbound
            .get(neuron.uuid.as_str())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let Some(condition) = constant_condition(creature, ins, &values) else {
            continue;
        };

        let keep_negative = condition <= 0.0;
        for &index in ins {
            let role = parse_synapse_type(creature.synapses[index].synapse_type.as_deref());
            let taken = if keep_negative {
                role == SynapseType::Negative
            } else {
                !matches!(role, SynapseType::Negative | SynapseType::Condition)
            };
            if taken {
                next.synapses[index].synapse_type = None;
            } else {
                dropped[index] = true;
            }
        }

        next.neurons[neuron_index].squash = Some("IDENTITY".to_string());
        collapsed_ifs += 1;
    }

    if collapsed_ifs == 0 {
        return IfCollapse {
            creature: next,
            collapsed_ifs: 0,
            removed_synapses: 0,
        };
    }

    let removed_synapses = dropped.iter().filter(|gone| **gone).count();
    let synapses = std::mem::take(&mut next.synapses);
    next.synapses = synapses
        .into_iter()
        .zip(dropped)
        .filter_map(|(synapse, gone)| (!gone).then_some(synapse))
        .collect();
    next.memetic = None;

    IfCollapse {
        creature: next,
        collapsed_ifs,
        removed_synapses,
    }
}

fn is_if(neuron: &NeuronExport) -> bool {
    neuron
        .squash
        .as_deref()
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(|squash| squash == SquashType::If)
}

/// `Σ weight · value` over the condition edges among `ins`.
///
/// `None` when there is no condition edge, or when one of their sources has no
/// constant value.
fn constant_condition(
    creature: &CreatureExport,
    ins: &[usize],
    values: &HashMap<String, f64>,
) -> Option<f64> {
    let conditions: Vec<&SynapseExport> = ins
        .iter()
        .map(|&index| &creature.synapses[index])
        .filter(|synapse| {
            parse_synapse_type(synapse.synapse_type.as_deref()) == SynapseType::Condition
        })
        .collect();
    if conditions.is_empty() {
        return None;
    }

    let mut condition = 0.0;
    for synapse in conditions {
        condition += synapse.weight * *values.get(&synapse.from_uuid)?;
    }
    Some(condition)
}
