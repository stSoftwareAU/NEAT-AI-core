//! Build [`PropagateInput`] from a [`CreatureExport`] and fold reverse-topo
//! backprop into an export-indexed [`LearningSignal`](crate::backprop_signal::LearningSignal).
//!
//! The reverse-topological loop itself lives in [`crate::topological_backprop`],
//! which also trains the aggregate squashes (`IF` / `MINIMUM` / `MAXIMUM`)
//! through the links that carried each record's activation. This module holds
//! the per-creature topology caches and the per-record steps every trainer
//! shares; the training-data scan and the RNG stay with the trainer.

use crate::backprop_signal::BackpropConfig;
use crate::creature::{
    CreatureExport, input_wire_uuid, parse_squash_name, parse_synapse_type, validate_creature_width,
};
use crate::network::CompiledNetwork;
use crate::range::apply_get_range;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;
use crate::topological_backprop::{
    NEURON_TYPE_CONSTANT, NEURON_TYPE_HIDDEN, NEURON_TYPE_INPUT, NEURON_TYPE_OUTPUT, NeuronInput,
    PropagateError, PropagateInput, PropagateOutput, SynapseInput,
    propagate_topological_loop_with_roles,
};
use std::collections::{HashMap, HashSet, VecDeque};

/// Topology caches reused across training records for one creature.
#[derive(Debug, Clone)]
pub struct PropagateLayout {
    /// Virtual inputs + export neurons.
    pub neuron_count: usize,
    /// `creature.input`.
    pub input_count: usize,
    /// `creature.output`.
    pub output_count: usize,
    /// Squash / type / range templates (activations filled per record).
    pub neuron_templates: Vec<NeuronTemplate>,
    /// Synapses in export order.
    pub synapse_templates: Vec<SynapseTemplate>,
    /// Inward adjacency starts (per propagate neuron index).
    pub inward_starts: Vec<u32>,
    /// Inward adjacency counts.
    pub inward_counts: Vec<u32>,
    /// Flat inward synapse indices (export synapse ids).
    pub inward_synapse_indices: Vec<u32>,
    /// Reverse topological order (non-input indices, outputs first for forward-only).
    pub reverse_topo_order: Vec<u32>,
    /// UUID → propagate neuron index.
    pub uuid_to_prop: HashMap<String, usize>,
    /// One role per export synapse, in export order: neat-core selects each
    /// aggregate's carrying links from these per record.
    pub synapse_roles: Vec<SynapseType>,
}

/// Static per-neuron fields (activation filled per record).
#[derive(Debug, Clone)]
pub struct NeuronTemplate {
    /// The creature's own squash discriminant. neat-core presents an aggregate
    /// squash as `IDENTITY` over its carrying links itself.
    pub squash_type: u8,
    /// Neuron category code.
    pub neuron_type: u8,
    /// Bias snapshot from the creature (inputs use 0).
    pub bias: f64,
    /// Range low for target clamping.
    pub range_low: f32,
    /// Range high for target clamping.
    pub range_high: f32,
}

/// Static per-synapse fields (weights filled per record from creature).
#[derive(Debug, Clone)]
pub struct SynapseTemplate {
    /// Source propagate index.
    pub from: u32,
    /// Destination propagate index.
    pub to: u32,
    /// Export weight.
    pub weight: f64,
}

/// Sparse selection flags for one accumulate pass.
#[derive(Debug, Clone)]
pub struct SparseSelection {
    /// Neurons that accumulate weight/bias updates (`updateNeeded`).
    pub update_needed: HashSet<usize>,
    /// Neurons that participate in error distribution (`propagateNeeded`).
    pub propagate_needed: HashSet<usize>,
}

impl PropagateLayout {
    /// Build layout caches from a creature export.
    ///
    /// Refuses a creature that fails the observation-width rule
    /// ([`validate_creature_width`]: `1 <= input <= MAX_NODE_COUNT`,
    /// `output >= 1`) before sizing anything from the declared `input`, so an
    /// impossible width costs O(1) rather than one key and template per input.
    pub fn from_creature(creature: &CreatureExport) -> Result<Self, String> {
        validate_creature_width(creature).map_err(|e| e.to_string())?;
        let input_count = creature.input;
        let output_count = creature.output;
        let neuron_count = input_count + creature.neurons.len();

        let mut uuid_to_prop: HashMap<String, usize> = HashMap::new();
        for i in 0..input_count {
            uuid_to_prop.insert(input_wire_uuid(i), i);
        }
        for (i, n) in creature.neurons.iter().enumerate() {
            uuid_to_prop.insert(n.uuid.clone(), input_count + i);
        }

        let mut neuron_templates = Vec::with_capacity(neuron_count);
        for _ in 0..input_count {
            let (lo, hi) = apply_get_range(SquashType::Identity);
            neuron_templates.push(NeuronTemplate {
                squash_type: SquashType::Identity as u8,
                neuron_type: NEURON_TYPE_INPUT,
                bias: 0.0,
                range_low: lo,
                range_high: hi,
            });
        }
        for n in &creature.neurons {
            let squash = match n.squash.as_deref() {
                None => SquashType::Identity,
                Some(name) => parse_squash_name(name).map_err(|e| e.to_string())?,
            };
            let (lo, hi) = apply_get_range(squash);
            let neuron_type = match n.neuron_type.as_str() {
                "output" => NEURON_TYPE_OUTPUT,
                "constant" => NEURON_TYPE_CONSTANT,
                _ => NEURON_TYPE_HIDDEN,
            };
            neuron_templates.push(NeuronTemplate {
                squash_type: squash as u8,
                neuron_type,
                bias: n.bias,
                range_low: lo,
                range_high: hi,
            });
        }

        let mut synapse_templates = Vec::with_capacity(creature.synapses.len());
        let mut synapse_roles = Vec::with_capacity(creature.synapses.len());
        for s in &creature.synapses {
            let from = *uuid_to_prop
                .get(&s.from_uuid)
                .ok_or_else(|| format!("unknown synapse from {}", s.from_uuid))?;
            let to = *uuid_to_prop
                .get(&s.to_uuid)
                .ok_or_else(|| format!("unknown synapse to {}", s.to_uuid))?;
            synapse_templates.push(SynapseTemplate {
                from: from as u32,
                to: to as u32,
                weight: s.weight,
            });
            synapse_roles.push(parse_synapse_type(s.synapse_type.as_deref()));
        }

        let mut inward_lists: Vec<Vec<u32>> = vec![Vec::new(); neuron_count];
        for (syn_idx, syn) in synapse_templates.iter().enumerate() {
            inward_lists[syn.to as usize].push(syn_idx as u32);
        }
        let mut inward_starts = Vec::with_capacity(neuron_count);
        let mut inward_counts = Vec::with_capacity(neuron_count);
        let mut inward_synapse_indices = Vec::new();
        for list in &inward_lists {
            inward_starts.push(inward_synapse_indices.len() as u32);
            inward_counts.push(list.len() as u32);
            inward_synapse_indices.extend_from_slice(list);
        }

        // Forward-only creatures keep export order ≈ activation order; reverse
        // non-input indices so outputs (at the end) are visited first.
        let reverse_topo_order: Vec<u32> = (input_count..neuron_count)
            .rev()
            .map(|i| i as u32)
            .collect();

        Ok(Self {
            neuron_count,
            input_count,
            output_count,
            neuron_templates,
            synapse_templates,
            inward_starts,
            inward_counts,
            inward_synapse_indices,
            reverse_topo_order,
            uuid_to_prop,
            synapse_roles,
        })
    }
}

impl PropagateLayout {
    /// Build the per-record propagate neuron inputs.
    ///
    /// The layout and sparse selection are read through plain borrows on
    /// purpose: read through `&mut self` fields instead, this loop measured
    /// ~40% slower on a 2 500-neuron creature (the per-neuron hash-set lookups
    /// stop being hoisted). It is the hottest loop in the learning pass — keep
    /// it reading locals.
    #[inline(always)]
    pub fn neuron_inputs(
        &self,
        sparse: &SparseSelection,
        network: &CompiledNetwork,
    ) -> Vec<NeuronInput> {
        let layout = self;
        let mut neurons: Vec<NeuronInput> = Vec::with_capacity(layout.neuron_count);
        for (prop_idx, tmpl) in layout.neuron_templates.iter().enumerate() {
            let activation = network.activations().get(prop_idx).copied().unwrap_or(0.0);
            let hint = if prop_idx < layout.input_count {
                activation
            } else {
                let rel = prop_idx - layout.input_count;
                network
                    .hint_values()
                    .get(rel)
                    .copied()
                    .unwrap_or(activation)
            };
            neurons.push(NeuronInput {
                squash_type: tmpl.squash_type,
                neuron_type: tmpl.neuron_type,
                propagate_needed: sparse.propagate_needed.contains(&prop_idx),
                update_needed: sparse.update_needed.contains(&prop_idx),
                hint_value: hint,
                range_low: tmpl.range_low,
                range_high: tmpl.range_high,
                adjusted_activation: activation,
                adjusted_bias: tmpl.bias as f32,
            });
        }
        neurons
    }

    /// Build the record-independent synapse inputs (weights come from the
    /// creature, not the record), so a trainer builds them once per creature.
    pub fn synapse_inputs(&self) -> Vec<SynapseInput> {
        self.synapse_templates
            .iter()
            .map(|s| SynapseInput {
                from: s.from,
                to: s.to,
                original_weight: s.weight as f32,
                adjusted_weight: s.weight as f32,
                is_self_loop: s.from == s.to,
            })
            .collect()
    }

    /// Run the reverse-topological loop for one record.
    ///
    /// `neurons` comes from [`Self::neuron_inputs`], `synapses` from
    /// [`Self::synapse_inputs`] and `expected` is the record's targets. The
    /// fallback counts are dropped; a faulting record (a non-finite value, say)
    /// is the caller's to report.
    pub fn propagate(
        &self,
        neurons: &[NeuronInput],
        synapses: &[SynapseInput],
        expected: &[f32],
        config: &BackpropConfig,
    ) -> Result<PropagateOutput, PropagateError> {
        let layout = self;
        let input = PropagateInput {
            neurons,
            synapses,
            inward_starts: &layout.inward_starts,
            inward_counts: &layout.inward_counts,
            inward_synapse_indices: &layout.inward_synapse_indices,
            reverse_topo_order: &layout.reverse_topo_order,
            expected,
            input_count: layout.input_count as u32,
            output_count: layout.output_count as u32,
            plank_constant: config.plank_constant as f32,
            normalise_gradients: config.normalise_gradients,
        };
        let (output, _) = propagate_topological_loop_with_roles(&input, &layout.synapse_roles)?;
        Ok(output)
    }
}

/// Select sparse neurons with an injected index source (TS `SparseConfig` /
/// `chooseNeurons`).
///
/// When `sparse_ratio >= 1.0`, every hidden/output neuron is selected and
/// `pick` is never called. Otherwise the Fisher–Yates shuffle calls `pick(i)`
/// for `i` from the last pool index down to `1`, and `pick` must return an
/// index in `0..=i`. A caller holding a `rand::Rng` passes
/// `|i| rng.random_range(0..=i)` to reproduce the original draw sequence.
///
/// # Panics
///
/// Panics if `pick` returns an index greater than `i`.
pub fn select_sparse(
    creature: &CreatureExport,
    layout: &PropagateLayout,
    config: &BackpropConfig,
    mut pick: impl FnMut(usize) -> usize,
) -> SparseSelection {
    let eligible: Vec<usize> = creature
        .neurons
        .iter()
        .enumerate()
        .filter(|(_, n)| n.neuron_type == "hidden" || n.neuron_type == "output")
        .map(|(i, _)| layout.input_count + i)
        .collect();

    let mut update_needed = HashSet::new();
    if config.sparse_ratio >= 1.0 - f64::EPSILON || eligible.is_empty() {
        update_needed.extend(eligible.iter().copied());
    } else {
        let target = ((eligible.len() as f64) * config.sparse_ratio.clamp(0.0, 1.0))
            .ceil()
            .max(1.0) as usize;
        let mut pool = eligible.clone();
        // Fisher–Yates with injected index source.
        for i in (1..pool.len()).rev() {
            let j = pick(i);
            assert!(
                j <= i,
                "select_sparse: pick({i}) returned {j}, which is outside 0..={i}"
            );
            pool.swap(i, j);
        }
        update_needed.extend(pool.into_iter().take(target));
    }

    // Paths-to-output: BFS forward from selected neurons along outgoing edges.
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    for syn in &layout.synapse_templates {
        outgoing
            .entry(syn.from as usize)
            .or_default()
            .push(syn.to as usize);
    }
    let mut propagate_needed = update_needed.clone();
    let mut queue: VecDeque<usize> = update_needed.iter().copied().collect();
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = outgoing.get(&cur) {
            for &n in nexts {
                if propagate_needed.insert(n) {
                    queue.push_back(n);
                }
            }
        }
    }

    SparseSelection {
        update_needed,
        propagate_needed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backprop_signal::LearningSignal;
    use crate::creature::{compile_creature, parse_creature_json};

    const TINY_CHAIN: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Two hidden branches (`h1` value 1, `h2` value 2) feeding an aggregate
    /// output. `{SQUASH}` is substituted per test.
    const AGGREGATE_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"{SQUASH}"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
        {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
        {"fromUUID":"h1","toUUID":"o1","weight":1.0},
        {"fromUUID":"h2","toUUID":"o1","weight":1.0}
      ]
    }"#;

    /// Condition / positive / negative branches feeding an `IF` output.
    const IF_OUTPUT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"cond","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"pos","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"neg","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IF"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"cond","weight":1.0},
        {"fromUUID":"input-0","toUUID":"pos","weight":2.0},
        {"fromUUID":"input-0","toUUID":"neg","weight":3.0},
        {"fromUUID":"cond","toUUID":"o1","weight":1.0,"type":"condition"},
        {"fromUUID":"pos","toUUID":"o1","weight":1.0,"type":"positive"},
        {"fromUUID":"neg","toUUID":"o1","weight":1.0,"type":"negative"}
      ]
    }"#;

    /// Accumulate one record of learning for `json` against `input → target`.
    fn learn_one(json: &str, input: f32, target: f32) -> (CreatureExport, LearningSignal) {
        let creature = parse_creature_json(json).unwrap();
        let learning = learn_records(&creature, &[(&[input], target)]);
        (creature, learning)
    }

    /// Accumulate learning over `records` (`inputs → target`), in order.
    fn learn_records(creature: &CreatureExport, records: &[(&[f32], f32)]) -> LearningSignal {
        let mut network = compile_creature(creature).unwrap();
        let cfg = BackpropConfig::default();
        let layout = PropagateLayout::from_creature(creature).unwrap();
        // Ratio 1.0 selects everything and draws nothing.
        let sparse = select_sparse(creature, &layout, &cfg, |_| {
            unreachable!("sparse_ratio 1.0 must not draw")
        });
        let synapses = layout.synapse_inputs();
        let mut learning = LearningSignal::new(creature.neurons.len(), creature.synapses.len());
        for (inputs, target) in records {
            let _traced = network.activate_and_trace(inputs, creature.output);
            let neurons = layout.neuron_inputs(&sparse, &network);
            let output = layout
                .propagate(&neurons, &synapses, &[*target], &cfg)
                .unwrap();
            learning.accumulate_propagate_output(&output, layout.input_count);
        }
        learning
    }

    fn bias_count(creature: &CreatureExport, learning: &LearningSignal, uuid: &str) -> f64 {
        let idx = creature
            .neurons
            .iter()
            .position(|n| n.uuid == uuid)
            .expect("neuron");
        learning.biases[idx].count
    }

    fn weight_count(creature: &CreatureExport, learning: &LearningSignal, from: &str) -> f64 {
        let idx = creature
            .synapses
            .iter()
            .position(|s| s.from_uuid == from && s.to_uuid == "o1")
            .expect("synapse");
        learning.weights[idx].count
    }

    /// `IF` / `MINIMUM` / `MAXIMUM` around standard neurons, two inputs,
    /// records that flip the `IF` branch and the `MINIMUM` / `MAXIMUM` winners.
    const MIXED_AGGREGATES: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 2,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"c","bias":0.05,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"p","bias":-0.1,"squash":"TANH"},
        {"type":"hidden","uuid":"n","bias":0.2,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"iff","bias":0.0,"squash":"IF"},
        {"type":"hidden","uuid":"mn","bias":0.15,"squash":"MINIMUM"},
        {"type":"hidden","uuid":"mx","bias":-0.05,"squash":"MAXIMUM"},
        {"type":"hidden","uuid":"me","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.1,"squash":"TANH"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"input-1","toUUID":"p","weight":0.7},
        {"fromUUID":"input-0","toUUID":"p","weight":0.2},
        {"fromUUID":"input-1","toUUID":"n","weight":-1.3},
        {"fromUUID":"c","toUUID":"iff","weight":1.1,"type":"condition"},
        {"fromUUID":"p","toUUID":"iff","weight":0.8,"type":"positive"},
        {"fromUUID":"n","toUUID":"iff","weight":0.6,"type":"negative"},
        {"fromUUID":"input-1","toUUID":"iff","weight":0.35},
        {"fromUUID":"p","toUUID":"mn","weight":1.2},
        {"fromUUID":"n","toUUID":"mn","weight":0.9},
        {"fromUUID":"input-0","toUUID":"mn","weight":0.5},
        {"fromUUID":"p","toUUID":"mx","weight":-0.7},
        {"fromUUID":"n","toUUID":"mx","weight":0.45},
        {"fromUUID":"c","toUUID":"mx","weight":0.25},
        {"fromUUID":"iff","toUUID":"me","weight":0.6},
        {"fromUUID":"mn","toUUID":"me","weight":-0.8},
        {"fromUUID":"me","toUUID":"o1","weight":0.9},
        {"fromUUID":"mx","toUUID":"o1","weight":-0.4},
        {"fromUUID":"c","toUUID":"o1","weight":0.3}
      ]
    }"#;

    /// The learning signal `MIXED_AGGREGATES` accumulated over its six records
    /// with the pre-#929 trainer (`IF` / `MINIMUM` / `MAXIMUM` linearised in
    /// this crate before the loop), printed with `{:?}`. Moving the selection
    /// into neat-core must not change it: every count and flag matches
    /// exactly, and every number within float rounding (see
    /// [`assert_debug_close`]).
    const MIXED_AGGREGATES_SIGNAL: &str = "LearningSignal { biases: [BiasSignal { count: 6.0, total_adjusted_bias: -48.846315428614616, no_change: false }, BiasSignal { count: 5.0, total_adjusted_bias: -0.6352668926119804, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 11.603973925113678, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -11.074091508984566, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 11.919941678643227, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 0.919307429343462, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -15.46040853485465, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -1.5457128919661045, no_change: false }], weights: [WeightSignal { count: 6.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.8000000268220901, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -44.923723101615906, total_negative_adjusted_value: -2.622591719031334 }, WeightSignal { count: 5.0, total_positive_activation: 2.5, total_negative_activation: 1.199999988079071, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -1.131298005580902, total_negative_adjusted_value: -0.84486024081707 }, WeightSignal { count: 5.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.600000023841858, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -4.489792913198471, total_negative_adjusted_value: -0.3434373289346695 }, WeightSignal { count: 6.0, total_positive_activation: 3.600000023841858, total_negative_activation: 1.199999988079071, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: 7.957085192203522, total_negative_adjusted_value: -0.6731109321117401 }, WeightSignal { count: 0.0, total_positive_activation: 0.0, total_negative_activation: 0.0, count_positive: 0.0, count_negative: 0.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 1.2959522306919098, total_negative_activation: 0.5716699957847595, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: -1.8493642807006836, total_negative_adjusted_value: -0.4568251967430115 }, WeightSignal { count: 3.0, total_positive_activation: 0.5900000333786011, total_negative_activation: 1.6799998879432678, count_positive: 1.0, count_negative: 2.0, total_positive_adjusted_value: 0.28459590673446655, total_negative_adjusted_value: -0.7401097416877747 }, WeightSignal { count: 3.0, total_positive_activation: 2.0, total_negative_activation: 0.8999999761581421, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: -7.688227832317352, total_negative_adjusted_value: -0.31373393535614014 }, WeightSignal { count: 2.0, total_positive_activation: 0.0, total_negative_activation: 0.9769912958145142, count_positive: 0.0, count_negative: 2.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -1.1260296702384949 }, WeightSignal { count: 3.0, total_positive_activation: 0.0, total_negative_activation: 3.4299997687339783, count_positive: 0.0, count_negative: 3.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 7.8845409750938416 }, WeightSignal { count: 1.0, total_positive_activation: 0.0, total_negative_activation: 1.0, count_positive: 0.0, count_negative: 1.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -0.4979584813117981 }, WeightSignal { count: 2.0, total_positive_activation: 0.049958374351263046, total_negative_activation: 0.40532130002975464, count_positive: 1.0, count_negative: 1.0, total_positive_adjusted_value: -0.03193144127726555, total_negative_adjusted_value: 0.3257347345352173 }, WeightSignal { count: 1.0, total_positive_activation: 1.3700000047683716, total_negative_activation: 0.0, count_positive: 1.0, count_negative: 0.0, total_positive_adjusted_value: -0.33634674549102783, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 3.0999999046325684, total_negative_activation: 0.15000000596046448, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 2.9737926721572876, total_negative_adjusted_value: -0.10918775945901871 }, WeightSignal { count: 6.0, total_positive_activation: 2.0907617807388306, total_negative_activation: 1.7803359925746918, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -5.551798775792122, total_negative_adjusted_value: -0.9064013659954071 }, WeightSignal { count: 6.0, total_positive_activation: 0.0, total_negative_activation: 3.8593893349170685, count_positive: 0.0, count_negative: 6.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -5.728441819548607 }, WeightSignal { count: 6.0, total_positive_activation: 3.3083653301000595, total_negative_activation: 0.034598350524902344, count_positive: 5.0, count_negative: 1.0, total_positive_adjusted_value: -10.938260540366173, total_negative_adjusted_value: -0.029716860502958298 }, WeightSignal { count: 6.0, total_positive_activation: 1.4752248227596283, total_negative_activation: 0.17247086763381958, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -1.1052721962332726, total_negative_adjusted_value: 0.09644768387079239 }, WeightSignal { count: 6.0, total_positive_activation: 3.549999922513962, total_negative_activation: 1.6500000059604645, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -16.070669442415237, total_negative_adjusted_value: -0.6557522118091583 }] }";

    #[test]
    fn aggregates_train_exactly_as_they_did_when_linearised_in_the_trainers() {
        let records: [([f32; 2], f32); 6] = [
            ([1.0, 0.5], 0.3),
            ([-1.0, 0.5], -0.2),
            ([0.4, -0.9], 0.6),
            ([-0.6, -0.3], 0.1),
            ([2.0, 1.5], -0.5),
            ([-0.2, 1.1], 0.8),
        ];
        let records: Vec<(&[f32], f32)> = records.iter().map(|(i, t)| (&i[..], *t)).collect();
        let creature = parse_creature_json(MIXED_AGGREGATES).unwrap();
        let learning = learn_records(&creature, &records);
        let printed = format!("{learning:?}");
        assert_debug_close(&printed, MIXED_AGGREGATES_SIGNAL);
    }

    /// NEAT-AI-Backpropagation's copy of the [`MIXED_AGGREGATES`] golden, so the
    /// shared layout is held to both trainers' recorded signals (Issue #1013).
    /// The fixture and its doc comment below are copied verbatim from
    /// NEAT-AI-Backpropagation `Develop` @ `39ff513`,
    /// `backpropagation/src/propagate_layout.rs` lines 706-751, with only the
    /// constant names changed to sit beside Lamarck's.
    ///
    /// Every aggregate kind around standard neurons, two inputs, records that
    /// flip the `IF` branch and the `MINIMUM` / `MAXIMUM` winners.
    ///
    /// Neuron `me` was a `MEAN` of `iff` and `mn` (weights 0.6 / -0.8) until
    /// neat-core v0.44.0 dropped `MEAN` (core #982). It is now an `IDENTITY`
    /// neuron with the weights halved (0.3 / -0.4), which gives the same
    /// activation. [`MIXED_AGGREGATES_IDENTITY_ME_SIGNAL`] was recorded again with the
    /// pre-#929 trainer (commit `32b9463^`) on this creature, so the check
    /// still compares against the old trainer.
    const MIXED_AGGREGATES_IDENTITY_ME: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 2,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"c","bias":0.05,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"p","bias":-0.1,"squash":"TANH"},
        {"type":"hidden","uuid":"n","bias":0.2,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"iff","bias":0.0,"squash":"IF"},
        {"type":"hidden","uuid":"mn","bias":0.15,"squash":"MINIMUM"},
        {"type":"hidden","uuid":"mx","bias":-0.05,"squash":"MAXIMUM"},
        {"type":"hidden","uuid":"me","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.1,"squash":"TANH"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"input-1","toUUID":"p","weight":0.7},
        {"fromUUID":"input-0","toUUID":"p","weight":0.2},
        {"fromUUID":"input-1","toUUID":"n","weight":-1.3},
        {"fromUUID":"c","toUUID":"iff","weight":1.1,"type":"condition"},
        {"fromUUID":"p","toUUID":"iff","weight":0.8,"type":"positive"},
        {"fromUUID":"n","toUUID":"iff","weight":0.6,"type":"negative"},
        {"fromUUID":"input-1","toUUID":"iff","weight":0.35},
        {"fromUUID":"p","toUUID":"mn","weight":1.2},
        {"fromUUID":"n","toUUID":"mn","weight":0.9},
        {"fromUUID":"input-0","toUUID":"mn","weight":0.5},
        {"fromUUID":"p","toUUID":"mx","weight":-0.7},
        {"fromUUID":"n","toUUID":"mx","weight":0.45},
        {"fromUUID":"c","toUUID":"mx","weight":0.25},
        {"fromUUID":"iff","toUUID":"me","weight":0.3},
        {"fromUUID":"mn","toUUID":"me","weight":-0.4},
        {"fromUUID":"me","toUUID":"o1","weight":0.9},
        {"fromUUID":"mx","toUUID":"o1","weight":-0.4},
        {"fromUUID":"c","toUUID":"o1","weight":0.3}
      ]
    }"#;

    /// The learning signal NEAT-AI-Backpropagation recorded for
    /// [`MIXED_AGGREGATES_IDENTITY_ME`] over its six records with the pre-#929
    /// trainer, printed with `{:?}`: line 758 of the same file, verbatim. It is
    /// an independent oracle, never regenerated from this crate, so the shared
    /// code must reproduce it within float rounding (see [`assert_debug_close`]).
    const MIXED_AGGREGATES_IDENTITY_ME_SIGNAL: &str = "LearningSignal { biases: [BiasSignal { count: 6.0, total_adjusted_bias: -13.571812763810158, no_change: false }, BiasSignal { count: 5.0, total_adjusted_bias: -1.4761449694633484, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 1.056907206773758, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -1.237793043255806, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: 2.0307781398296356, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.8053874485194683, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.8236491363495588, no_change: false }, BiasSignal { count: 6.0, total_adjusted_bias: -0.0725177600979805, no_change: false }], weights: [WeightSignal { count: 6.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.8000000268220901, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -10.216597318649292, total_negative_adjusted_value: -2.0552157908678055 }, WeightSignal { count: 5.0, total_positive_activation: 2.5, total_negative_activation: 1.199999988079071, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: 0.9756469130516052, total_negative_adjusted_value: -0.8367532342672348 }, WeightSignal { count: 5.0, total_positive_activation: 3.4000000059604645, total_negative_activation: 1.600000023841858, count_positive: 3.0, count_negative: 2.0, total_positive_adjusted_value: -0.7081978097558022, total_negative_adjusted_value: -0.309605248272419 }, WeightSignal { count: 6.0, total_positive_activation: 3.600000023841858, total_negative_activation: 1.199999988079071, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -2.775038003921509, total_negative_adjusted_value: -0.4880547821521759 }, WeightSignal { count: 0.0, total_positive_activation: 0.0, total_negative_activation: 0.0, count_positive: 0.0, count_negative: 0.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 1.2959522306919098, total_negative_activation: 0.5716699957847595, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 0.6152125895023346, total_negative_adjusted_value: -0.4570866823196411 }, WeightSignal { count: 3.0, total_positive_activation: 0.5900000333786011, total_negative_activation: 1.6799998879432678, count_positive: 1.0, count_negative: 2.0, total_positive_adjusted_value: 0.36541977524757385, total_negative_adjusted_value: -0.6237822473049164 }, WeightSignal { count: 3.0, total_positive_activation: 2.0, total_negative_activation: 0.8999999761581421, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: -0.5127486884593964, total_negative_adjusted_value: -0.31438201665878296 }, WeightSignal { count: 2.0, total_positive_activation: 0.0, total_negative_activation: 0.9769912958145142, count_positive: 0.0, count_negative: 2.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -1.1804365813732147 }, WeightSignal { count: 3.0, total_positive_activation: 0.0, total_negative_activation: 3.4299997687339783, count_positive: 0.0, count_negative: 3.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -1.948860764503479 }, WeightSignal { count: 1.0, total_positive_activation: 0.0, total_negative_activation: 1.0, count_positive: 0.0, count_negative: 1.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: -0.49931374192237854 }, WeightSignal { count: 2.0, total_positive_activation: 0.049958374351263046, total_negative_activation: 0.40532130002975464, count_positive: 1.0, count_negative: 1.0, total_positive_adjusted_value: -0.03292738273739815, total_negative_adjusted_value: 0.269900381565094 }, WeightSignal { count: 1.0, total_positive_activation: 1.3700000047683716, total_negative_activation: 0.0, count_positive: 1.0, count_negative: 0.0, total_positive_adjusted_value: -0.3136894106864929, total_negative_adjusted_value: 0.0 }, WeightSignal { count: 3.0, total_positive_activation: 3.0999999046325684, total_negative_activation: 0.15000000596046448, count_positive: 2.0, count_negative: 1.0, total_positive_adjusted_value: 1.4162710309028625, total_negative_adjusted_value: -0.2421880066394806 }, WeightSignal { count: 6.0, total_positive_activation: 2.0907617807388306, total_negative_activation: 1.7803359925746918, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: 0.1403651088476181, total_negative_adjusted_value: -0.41857529431581497 }, WeightSignal { count: 6.0, total_positive_activation: 0.0, total_negative_activation: 3.8593893349170685, count_positive: 0.0, count_negative: 6.0, total_positive_adjusted_value: 0.0, total_negative_adjusted_value: 1.091444469988346 }, WeightSignal { count: 6.0, total_positive_activation: 1.6541826650500298, total_negative_activation: 0.017299175262451172, count_positive: 5.0, count_negative: 1.0, total_positive_adjusted_value: 0.7471332028508186, total_negative_adjusted_value: -0.015222295187413692 }, WeightSignal { count: 6.0, total_positive_activation: 1.4752248227596283, total_negative_activation: 0.17247086763381958, count_positive: 4.0, count_negative: 2.0, total_positive_adjusted_value: -0.46899281442165375, total_negative_adjusted_value: 0.15004616230726242 }, WeightSignal { count: 6.0, total_positive_activation: 3.549999922513962, total_negative_activation: 1.6500000059604645, count_positive: 3.0, count_negative: 3.0, total_positive_adjusted_value: -3.7895047664642334, total_negative_adjusted_value: -0.3259391039609909 }] }";

    #[test]
    fn aggregates_train_exactly_as_backpropagation_recorded() {
        let records: [([f32; 2], f32); 6] = [
            ([1.0, 0.5], 0.3),
            ([-1.0, 0.5], -0.2),
            ([0.4, -0.9], 0.6),
            ([-0.6, -0.3], 0.1),
            ([2.0, 1.5], -0.5),
            ([-0.2, 1.1], 0.8),
        ];
        let records: Vec<(&[f32], f32)> = records.iter().map(|(i, t)| (&i[..], *t)).collect();
        let creature = parse_creature_json(MIXED_AGGREGATES_IDENTITY_ME).unwrap();
        let learning = learn_records(&creature, &records);
        let printed = format!("{learning:?}");
        assert_debug_close(&printed, MIXED_AGGREGATES_IDENTITY_ME_SIGNAL);
    }

    /// Split a `{:?}` dump into its text with every number replaced by `#`,
    /// and the numbers in order.
    fn split_numbers(dump: &str) -> (String, Vec<f64>) {
        let mut skeleton = String::new();
        let mut numbers = Vec::new();
        let mut chars = dump.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let starts_number = c.is_ascii_digit()
                || (c == '-' && chars.peek().is_some_and(|(_, n)| n.is_ascii_digit()));
            if !starts_number {
                skeleton.push(c);
                continue;
            }
            let mut end = start + c.len_utf8();
            while let Some(&(i, n)) = chars.peek() {
                if !(n.is_ascii_digit() || matches!(n, '.' | 'e' | 'E' | '-' | '+')) {
                    break;
                }
                end = i + n.len_utf8();
                chars.next();
            }
            numbers.push(dump[start..end].parse().expect("a number in the dump"));
            skeleton.push('#');
        }
        (skeleton, numbers)
    }

    /// The two `{:?}` dumps have the same shape and the same numbers within
    /// float rounding.
    ///
    /// The signal runs through TANH, whose `f32` result can differ in its
    /// last bit between platforms' maths libraries, so a bit-exact golden
    /// passes on one machine and fails on another. A real change to how
    /// aggregates are trained moves these sums far more than 1e-5.
    fn assert_debug_close(actual: &str, expected: &str) {
        let (actual_shape, actual_numbers) = split_numbers(actual);
        let (expected_shape, expected_numbers) = split_numbers(expected);
        assert_eq!(actual_shape, expected_shape, "the dumps differ in shape");
        assert_eq!(actual_numbers.len(), expected_numbers.len());
        for (index, (a, e)) in actual_numbers.iter().zip(&expected_numbers).enumerate() {
            let tolerance = 1e-6 + 1e-5 * a.abs().max(e.abs());
            assert!(
                (a - e).abs() <= tolerance,
                "number {index} differs: {a} vs {e}\nactual: {actual}"
            );
        }
    }

    #[test]
    fn assert_debug_close_tells_rounding_from_a_real_change() {
        let golden = "S { count: 6.0, total: -13.571812763810158, flag: false }";
        assert_debug_close(
            "S { count: 6.0, total: -13.571820393204689, flag: false }",
            golden,
        );
        for changed in [
            "S { count: 6.0, total: -13.58, flag: false }",
            "S { count: 5.0, total: -13.571812763810158, flag: false }",
            "S { count: 6.0, total: -13.571812763810158, flag: true }",
            "S { count: 6.0, total: 1e-3, flag: false }",
        ] {
            let caught = std::panic::catch_unwind(|| assert_debug_close(changed, golden));
            assert!(caught.is_err(), "{changed} passed as rounding");
        }
    }

    #[test]
    fn minimum_output_propagates_blame_to_the_winning_branch() {
        // o1 = min(h1=1, h2=2) = 1; target 2 ⇒ error 1 routed through h1.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MINIMUM"), 1.0, 2.0);
        // One record, so every neuron the error reaches counts exactly 1.0.
        assert_eq!(
            bias_count(&creature, &learning, "o1"),
            1.0,
            "aggregate output must accumulate a bias signal"
        );
        assert_eq!(
            bias_count(&creature, &learning, "h1"),
            1.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(
            bias_count(&creature, &learning, "h2"),
            0.0,
            "the losing branch must not receive blame"
        );
        assert_eq!(weight_count(&creature, &learning, "h1"), 1.0);
        assert_eq!(weight_count(&creature, &learning, "h2"), 0.0);
    }

    #[test]
    fn maximum_output_propagates_blame_to_the_winning_branch() {
        // o1 = max(h1=1, h2=2) = 2; target 3 ⇒ error 1 routed through h2.
        let (creature, learning) =
            learn_one(&AGGREGATE_OUTPUT.replace("{SQUASH}", "MAXIMUM"), 1.0, 3.0);
        // One record: each trained neuron counts exactly 1.0.
        assert_eq!(bias_count(&creature, &learning, "o1"), 1.0);
        assert_eq!(
            bias_count(&creature, &learning, "h2"),
            1.0,
            "the winning branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn if_output_propagates_blame_to_the_taken_branch_only() {
        // cond = 1 > 0 ⇒ positive branch (pos=2) is taken; target 4 ⇒ error 2.
        let (creature, learning) = learn_one(IF_OUTPUT, 1.0, 4.0);
        // One record: each trained neuron counts exactly 1.0.
        assert_eq!(bias_count(&creature, &learning, "o1"), 1.0);
        assert_eq!(
            bias_count(&creature, &learning, "pos"),
            1.0,
            "the taken branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "neg"), 0.0);
        assert_eq!(
            bias_count(&creature, &learning, "cond"),
            0.0,
            "condition links gate the branch, they do not carry its error"
        );
    }

    #[test]
    fn if_output_propagates_blame_to_the_negative_branch_when_the_condition_is_not_positive() {
        // input -1 ⇒ cond = -1, so the negative branch (neg = -3) is taken;
        // target 0 ⇒ error 3.
        let (creature, learning) = learn_one(IF_OUTPUT, -1.0, 0.0);
        // One record: each trained neuron counts exactly 1.0.
        assert_eq!(bias_count(&creature, &learning, "o1"), 1.0);
        assert_eq!(
            bias_count(&creature, &learning, "neg"),
            1.0,
            "the taken negative branch must receive propagated blame"
        );
        assert_eq!(bias_count(&creature, &learning, "pos"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "cond"), 0.0);
        assert_eq!(weight_count(&creature, &learning, "neg"), 1.0);
        assert_eq!(weight_count(&creature, &learning, "pos"), 0.0);
    }

    #[test]
    fn an_aggregate_fed_by_an_aggregate_routes_blame_down_the_winning_path() {
        // h1 = 1 and h2 = 2 feed both a MINIMUM (m = 1) and a MAXIMUM (x = 2);
        // o1 = max(m, x) = 2 picks the MAXIMUM, which picks h2. Only that path
        // may train.
        const NESTED: &str = r#"{
          "semanticVersion": "4.0.0",
          "forwardOnly": true,
          "input": 1,
          "output": 1,
          "neurons": [
            {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"h2","bias":0.0,"squash":"IDENTITY"},
            {"type":"hidden","uuid":"m","bias":0.0,"squash":"MINIMUM"},
            {"type":"hidden","uuid":"x","bias":0.0,"squash":"MAXIMUM"},
            {"type":"output","uuid":"o1","bias":0.0,"squash":"MAXIMUM"}
          ],
          "synapses": [
            {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
            {"fromUUID":"input-0","toUUID":"h2","weight":2.0},
            {"fromUUID":"h1","toUUID":"m","weight":1.0},
            {"fromUUID":"h2","toUUID":"m","weight":1.0},
            {"fromUUID":"h1","toUUID":"x","weight":1.0},
            {"fromUUID":"h2","toUUID":"x","weight":1.0},
            {"fromUUID":"m","toUUID":"o1","weight":1.0},
            {"fromUUID":"x","toUUID":"o1","weight":1.0}
          ]
        }"#;
        let (creature, learning) = learn_one(NESTED, 1.0, 3.0);
        // One record: each trained neuron on the winning path counts exactly 1.0.
        assert_eq!(bias_count(&creature, &learning, "o1"), 1.0);
        assert_eq!(bias_count(&creature, &learning, "x"), 1.0);
        assert_eq!(bias_count(&creature, &learning, "h2"), 1.0);
        assert_eq!(bias_count(&creature, &learning, "m"), 0.0);
        assert_eq!(bias_count(&creature, &learning, "h1"), 0.0);
    }

    #[test]
    fn hidden_neuron_receives_propagated_blame() {
        // activation path: input=1 → h1=1 → o1=1; target=2 ⇒ error at output.
        let (_creature, learning) = learn_one(TINY_CHAIN, 1.0, 2.0);
        // export index 0 = h1, 1 = o1
        // One record, so each neuron and each synapse on the path counts
        // exactly 1.0.
        assert_eq!(
            learning.biases[0].count, 1.0,
            "hidden must receive propagated bias signal"
        );
        assert_eq!(
            learning.biases[1].count, 1.0,
            "output must accumulate bias signal"
        );
        assert_eq!(learning.weights.len(), 2);
        assert!(learning.weights.iter().all(|w| w.count == 1.0));
    }

    #[test]
    fn sparse_ratio_one_selects_all_eligible() {
        let creature = parse_creature_json(TINY_CHAIN).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig::default();
        let sparse = select_sparse(&creature, &layout, &cfg, |_| {
            unreachable!("sparse_ratio 1.0 must not draw")
        });
        assert!(sparse.update_needed.contains(&1)); // h1
        assert!(sparse.update_needed.contains(&2)); // o1
        assert!(!sparse.update_needed.contains(&0)); // input
    }

    #[test]
    fn accumulated_signal_moves_the_output_bias() {
        let (creature, learning) = learn_one(TINY_CHAIN, 1.0, 2.0);
        let cfg = BackpropConfig::default();
        let current = creature.neurons[1].bias;
        let proposed = learning.biases[1].propose(current, &cfg, cfg.learning_rate);
        // Output o1 activates at 1 against target 2, so its adjusted bias
        // is the error 1.0 on top of the current bias 0.0: count = 1,
        // total_adjusted_bias = 1.0 (checked below). calculate_bias then
        // takes effective_generations = min(generations 1, count * 2) = 1,
        // total = 1.0 + 0.0 * 1 = 1.0, samples = 1 + 1 = 2, so the target
        // bias is 0.5. limit_bias steps learning_rate (0.01) of the way:
        // 0.0 + 0.01 * (0.5 - 0.0) = 0.005, well inside the 10.0 step cap.
        assert_eq!(learning.biases[1].count, 1.0);
        assert!((learning.biases[1].total_adjusted_bias - 1.0).abs() < 1e-6);
        assert_eq!(current, 0.0);
        assert!(
            (proposed - 0.005).abs() < 1e-6,
            "proposed bias {proposed} should be 0.005"
        );
    }

    /// A creature declaring `input` inputs and one output neuron, no synapses.
    fn creature_with_width(input: usize) -> CreatureExport {
        CreatureExport {
            input,
            output: 1,
            neurons: vec![crate::creature::NeuronExport {
                neuron_type: "output".to_string(),
                uuid: "o1".to_string(),
                ..Default::default()
            }],
            synapses: Vec::new(),
            semantic_version: None,
            forward_only: true,
            memetic: None,
        }
    }

    #[test]
    fn a_legal_width_is_accepted() {
        let layout = PropagateLayout::from_creature(&creature_with_width(3)).unwrap();
        assert_eq!(layout.input_count, 3);
        assert_eq!(layout.neuron_count, 4);
    }

    #[test]
    fn an_input_width_past_the_ceiling_is_refused_before_it_is_walked() {
        let declared = crate::network::MAX_NODE_COUNT + 1;
        // TooManyNodes reports the whole declared node count: 65 536 + 1
        // inputs plus the one listed neuron.
        let expected = format!(
            "Creature has {} nodes, exceeding the maximum of 65536 addressable by a u16 source index",
            declared + 1
        );
        assert_eq!(crate::network::MAX_NODE_COUNT, 65_536);
        let err = PropagateLayout::from_creature(&creature_with_width(declared)).unwrap_err();
        assert_eq!(err, expected);
    }

    #[test]
    fn a_zero_input_width_is_refused() {
        let err = PropagateLayout::from_creature(&creature_with_width(0)).unwrap_err();
        assert_eq!(err, "Must have at least one input neurons was: 0");
    }

    /// Four eligible neurons (`a`, `b`, `c`, `o`) chained to the output; `a`
    /// and `b` also reach `o` directly.
    const FOUR_ELIGIBLE: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 1,
      "neurons": [
        {"type":"hidden","uuid":"a","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"b","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"c","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"a","weight":1.0},
        {"fromUUID":"input-0","toUUID":"b","weight":1.0},
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"a","toUUID":"o","weight":1.0},
        {"fromUUID":"b","toUUID":"o","weight":1.0},
        {"fromUUID":"c","toUUID":"o","weight":1.0}
      ]
    }"#;

    #[test]
    fn select_sparse_asks_for_each_shuffle_index_and_uses_the_answers() {
        // Propagate indices: input-0 = 0, a = 1, b = 2, c = 3, o = 4.
        // Eligible pool (export order) = [1, 2, 3, 4]; ratio 0.5 ⇒
        // target = ceil(4 * 0.5) = 2.
        //
        // Fisher–Yates calls pick(3), pick(2), pick(1), in that order.
        // Scripted answers 0, 0, 0:
        //   i=3, j=0: swap(3,0) → [4, 2, 3, 1]
        //   i=2, j=0: swap(2,0) → [3, 2, 4, 1]
        //   i=1, j=0: swap(1,0) → [2, 3, 4, 1]
        // The first two are taken ⇒ update_needed = {2, 3}.
        // Forward BFS along outgoing edges adds o (4) from both, and nothing
        // leaves o ⇒ propagate_needed = {2, 3, 4}.
        let creature = parse_creature_json(FOUR_ELIGIBLE).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig {
            sparse_ratio: 0.5,
            ..BackpropConfig::default()
        };
        let mut asked = Vec::new();
        let sparse = select_sparse(&creature, &layout, &cfg, |i| {
            asked.push(i);
            0
        });
        assert_eq!(asked, vec![3, 2, 1]);
        assert_eq!(sparse.update_needed, HashSet::from([2, 3]));
        assert_eq!(sparse.propagate_needed, HashSet::from([2, 3, 4]));
    }

    #[test]
    fn select_sparse_honours_a_different_scripted_shuffle() {
        // Same creature and pool [1, 2, 3, 4], target 2. Answers are the
        // identity (j = i), so every swap is a no-op: pool stays [1, 2, 3, 4]
        // and the first two are taken ⇒ update_needed = {1, 2}.
        // BFS from a (1) and b (2) reaches o (4) ⇒ propagate_needed =
        // {1, 2, 4}.
        let creature = parse_creature_json(FOUR_ELIGIBLE).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig {
            sparse_ratio: 0.5,
            ..BackpropConfig::default()
        };
        let sparse = select_sparse(&creature, &layout, &cfg, |i| i);
        assert_eq!(sparse.update_needed, HashSet::from([1, 2]));
        assert_eq!(sparse.propagate_needed, HashSet::from([1, 2, 4]));
    }

    #[test]
    #[should_panic(expected = "pick(3) returned 4")]
    fn select_sparse_refuses_an_index_beyond_the_shuffle_position() {
        let creature = parse_creature_json(FOUR_ELIGIBLE).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig {
            sparse_ratio: 0.5,
            ..BackpropConfig::default()
        };
        select_sparse(&creature, &layout, &cfg, |i| i + 1);
    }

    #[test]
    fn select_sparse_takes_the_asked_share_rounded_up_and_never_none() {
        let creature = parse_creature_json(FOUR_ELIGIBLE).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        for (sparse_ratio, expected) in [
            (-1.0, 1),
            (0.0, 1),
            (0.05, 1),
            (0.25, 1),
            (0.26, 2),
            (0.5, 2),
            (0.75, 3),
            (0.76, 4),
            (1.0, 4),
            (2.0, 4),
        ] {
            let cfg = BackpropConfig {
                sparse_ratio,
                ..BackpropConfig::default()
            };
            let sparse = select_sparse(&creature, &layout, &cfg, |i| i);
            assert_eq!(sparse.update_needed.len(), expected, "{sparse_ratio}");
            assert!(sparse.update_needed.is_subset(&sparse.propagate_needed));
            assert!(!sparse.propagate_needed.contains(&0), "input chosen");
        }
    }

    /// Two chains that never meet, `a` → `b` → `o1` and `c` → `o2`, and `d`,
    /// which leads nowhere.
    const TWO_CHAINS: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 2,
      "neurons": [
        {"type":"hidden","uuid":"a","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"b","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"c","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"d","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o2","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"a","weight":1.0},
        {"fromUUID":"input-0","toUUID":"c","weight":1.0},
        {"fromUUID":"input-0","toUUID":"d","weight":1.0},
        {"fromUUID":"a","toUUID":"b","weight":1.0},
        {"fromUUID":"b","toUUID":"o1","weight":1.0},
        {"fromUUID":"c","toUUID":"o2","weight":1.0}
      ]
    }"#;

    #[test]
    fn select_sparse_follows_each_path_to_its_own_output_only() {
        // Propagate indices: input-0 = 0, a = 1, b = 2, c = 3, d = 4, o1 = 5,
        // o2 = 6. One of six is taken: the neuron that ends up first in the
        // pool. Answering `chosen` once, at i = chosen, swaps it to the front
        // because every other answer leaves its position alone.
        let creature = parse_creature_json(TWO_CHAINS).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig {
            sparse_ratio: 0.1,
            ..BackpropConfig::default()
        };
        for (chosen, reached) in [
            (1, vec![1, 2, 5]),
            (2, vec![2, 5]),
            (3, vec![3, 6]),
            (4, vec![4]),
            (5, vec![5]),
            (6, vec![6]),
        ] {
            let at = chosen - 1;
            let sparse = select_sparse(&creature, &layout, &cfg, |i| if i == at { 0 } else { i });
            assert_eq!(sparse.update_needed, HashSet::from([chosen]));
            assert_eq!(sparse.propagate_needed, reached.into_iter().collect());
        }
    }

    /// `a` leads to `b`, `c` and `o1`, and `b` to both outputs. The constant `k`
    /// stands between the hidden neurons.
    const BRANCHES_AND_CONSTANT: &str = r#"{
      "semanticVersion": "4.0.0",
      "forwardOnly": true,
      "input": 1,
      "output": 2,
      "neurons": [
        {"type":"hidden","uuid":"a","bias":0.0,"squash":"IDENTITY"},
        {"type":"constant","uuid":"k","bias":1.0},
        {"type":"hidden","uuid":"b","bias":0.0,"squash":"IDENTITY"},
        {"type":"hidden","uuid":"c","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"},
        {"type":"output","uuid":"o2","bias":0.0,"squash":"IDENTITY"}
      ],
      "synapses": [
        {"fromUUID":"input-0","toUUID":"a","weight":1.0},
        {"fromUUID":"a","toUUID":"b","weight":1.0},
        {"fromUUID":"a","toUUID":"c","weight":1.0},
        {"fromUUID":"a","toUUID":"o1","weight":1.0},
        {"fromUUID":"k","toUUID":"c","weight":1.0},
        {"fromUUID":"b","toUUID":"o1","weight":1.0},
        {"fromUUID":"b","toUUID":"o2","weight":1.0},
        {"fromUUID":"c","toUUID":"o2","weight":1.0}
      ]
    }"#;

    #[test]
    fn select_sparse_follows_every_branch_of_a_path() {
        // Propagate indices: input-0 = 0, a = 1, k = 2, b = 3, c = 4, o1 = 5,
        // o2 = 6. The pool is [1, 3, 4, 5, 6], and `at` is the place in it of
        // the one neuron that is taken.
        let creature = parse_creature_json(BRANCHES_AND_CONSTANT).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        let cfg = BackpropConfig {
            sparse_ratio: 0.1,
            ..BackpropConfig::default()
        };
        for (at, chosen, reached) in [
            (0, 1, vec![1, 3, 4, 5, 6]),
            (1, 3, vec![3, 5, 6]),
            (2, 4, vec![4, 6]),
        ] {
            let sparse = select_sparse(&creature, &layout, &cfg, |i| if i == at { 0 } else { i });
            assert_eq!(sparse.update_needed, HashSet::from([chosen]));
            assert_eq!(sparse.propagate_needed, reached.into_iter().collect());
        }
    }

    #[test]
    fn select_sparse_never_takes_a_constant() {
        let creature = parse_creature_json(BRANCHES_AND_CONSTANT).unwrap();
        let layout = PropagateLayout::from_creature(&creature).unwrap();
        for sparse_ratio in [0.99, 1.0] {
            let cfg = BackpropConfig {
                sparse_ratio,
                ..BackpropConfig::default()
            };
            let sparse = select_sparse(&creature, &layout, &cfg, |i| i);
            assert_eq!(sparse.update_needed, HashSet::from([1, 3, 4, 5, 6]));
            assert_eq!(sparse.propagate_needed, HashSet::from([1, 3, 4, 5, 6]));
        }
    }
}
