//! A deterministic large creature for `compact_creature` at scale (Issue #779).
//!
//! One generator, shared by the large-creature correctness suite
//! (`tests/compact_creature_large.rs`) and the timing bench
//! (`benches/compact_creature.rs`), so the shape the bench
//! times is the shape the tests prove correct.
//!
//! Included by path (`#[path = "common/compact_scale.rs"] mod compact_scale;`)
//! rather than through `common/mod.rs`, so no target compiles a helper it does
//! not use.
//!
//! # Shape
//!
//! Inputs, then `hidden` TANH neurons in activation order, then the outputs.
//! Every planted removal is counted, so a test can derive what the compaction
//! must leave instead of trusting what it did:
//!
//! - **Live** structure: `hidden-i` takes a chain edge from `hidden-(i-1)`
//!   (`hidden-0` from `input-0`) plus `fan_in - 1` distinct earlier sources,
//!   and the last hidden neuron, plus `fan_in - 1` random hidden neurons,
//!   feeds every output. Every live weight has magnitude in `[0.05, 0.5]`, so
//!   no live neuron is a bridge (two or more inbound edges), none is constant
//!   (each has an inbound edge), TANH is not homogeneous (no large-weight
//!   rescale), and every live neuron reaches an output through the chain.
//! - **Dead** neurons: `dead` hidden TANH neurons, each fed by two inputs and
//!   feeding nothing. Cleanup removes them and their `2 * dead` inbound edges.
//! - **Zero** edges: `zero` extra forward edges of weight `0.0` between live
//!   neurons. The zero-weight prune removes them.
//! - **Tiny** edges: `tiny` extra forward edges of weight `1e-6` between live
//!   neurons. The safe pass keeps them; the aggressive pass removes them.

use std::collections::HashSet;

use neat_core::{CreatureExport, NeuronExport, SynapseExport};

/// The weight of a planted tiny edge: below `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`
/// (`1e-3`), non-zero.
pub const TINY_WEIGHT: f64 = 1e-6;

/// How a [`ScaleCreature`] is built.
#[derive(Debug, Clone, Copy)]
pub struct ScaleSpec {
    pub inputs: usize,
    pub outputs: usize,
    pub hidden: usize,
    pub fan_in: usize,
    pub dead: usize,
    pub zero: usize,
    pub tiny: usize,
    pub seed: u64,
}

/// A mid-size creature: every planted kind many times over, small enough for
/// a debug-build test.
pub const MEDIUM: ScaleSpec = ScaleSpec {
    inputs: 8,
    outputs: 4,
    hidden: 1_000,
    fan_in: 12,
    dead: 50,
    zero: 400,
    tiny: 400,
    seed: 779,
};

/// The NEAT-AI synthetic baseline's size class: eight inputs, four outputs,
/// 5,288 hidden (5,300 neurons including inputs) and about 87k synapses
/// (`docs/research/compaction-synthetic-performance.md`).
pub const PRODUCTION_SCALE: ScaleSpec = ScaleSpec {
    inputs: 8,
    outputs: 4,
    hidden: 5_288 - 200,
    fan_in: 16,
    dead: 200,
    zero: 2_000,
    tiny: 2_000,
    seed: 1_910,
};

/// A generated creature and the counts its planted structure implies.
pub struct ScaleCreature {
    pub creature: CreatureExport,
    /// Live hidden plus output neurons: what a safe compaction must keep.
    pub live_neurons: usize,
    /// Live synapses, tiny edges included: what a safe compaction must keep.
    pub live_synapses: usize,
    /// UUIDs of the planted dead neurons.
    pub dead_uuids: Vec<String>,
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// A live weight: magnitude in `[0.05, 0.5]`, either sign.
    fn weight(&mut self) -> f64 {
        let magnitude = 0.05 + 0.45 * (self.next() % 10_000) as f64 / 10_000.0;
        if self.next() % 2 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

fn neuron(neuron_type: &str, uuid: String, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid,
        bias,
        squash: Some("TANH".to_string()),
        tags: None,
        frozen: None,
    }
}

/// Build the creature `spec` describes. Deterministic in `spec.seed`.
pub fn build(spec: &ScaleSpec) -> ScaleCreature {
    let mut rng = Lcg(spec.seed);
    let input = |i: usize| format!("input-{i}");
    let hidden = |i: usize| format!("hidden-{i}");
    let output = |i: usize| format!("output-{i}");
    // Activation position of a source: inputs first, then hidden in order.
    let source_uuid = |position: usize| {
        if position < spec.inputs {
            input(position)
        } else {
            hidden(position - spec.inputs)
        }
    };

    let mut neurons = Vec::new();
    let mut synapses = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut push = |synapses: &mut Vec<SynapseExport>, from: String, to: String, weight: f64| {
        if seen.insert((from.clone(), to.clone())) {
            synapses.push(SynapseExport {
                from_uuid: from,
                to_uuid: to,
                weight,
                synapse_type: None,
                frozen: None,
            });
            true
        } else {
            false
        }
    };

    for i in 0..spec.hidden {
        neurons.push(neuron("hidden", hidden(i), rng.weight()));
        let chain = if i == 0 { input(0) } else { hidden(i - 1) };
        let weight = rng.weight();
        push(&mut synapses, chain, hidden(i), weight);
        let earlier = spec.inputs + i;
        let mut added = 1;
        while added < spec.fan_in.min(earlier) {
            let weight = rng.weight();
            if push(
                &mut synapses,
                source_uuid(rng.below(earlier)),
                hidden(i),
                weight,
            ) {
                added += 1;
            }
        }
    }
    for o in 0..spec.outputs {
        neurons.push(neuron("output", output(o), rng.weight()));
        let weight = rng.weight();
        push(&mut synapses, hidden(spec.hidden - 1), output(o), weight);
        let mut added = 1;
        while added < spec.fan_in.min(spec.hidden) {
            let weight = rng.weight();
            if push(
                &mut synapses,
                hidden(rng.below(spec.hidden)),
                output(o),
                weight,
            ) {
                added += 1;
            }
        }
    }

    // Extra forward edges between live hidden neurons, weighted 0.0 or 1e-6.
    let mut plant = |synapses: &mut Vec<SynapseExport>, count: usize, weight: f64| {
        let mut planted = 0;
        while planted < count {
            let to = 1 + rng.below(spec.hidden - 1);
            let from = source_uuid(rng.below(spec.inputs + to));
            if push(synapses, from, hidden(to), weight) {
                planted += 1;
            }
        }
    };
    plant(&mut synapses, spec.zero, 0.0);
    let zero_edges = spec.zero;
    plant(&mut synapses, spec.tiny, TINY_WEIGHT);

    let live_neurons = spec.hidden + spec.outputs;
    let live_synapses = synapses.len() - zero_edges;

    // Dead neurons sit before the outputs and feed nothing.
    let mut dead_uuids = Vec::new();
    let mut dead_neurons = Vec::new();
    for d in 0..spec.dead {
        let uuid = format!("dead-{d}");
        dead_neurons.push(neuron("hidden", uuid.clone(), 0.1));
        synapses.push(SynapseExport {
            from_uuid: input(d % spec.inputs),
            to_uuid: uuid.clone(),
            weight: 0.3,
            synapse_type: None,
            frozen: None,
        });
        synapses.push(SynapseExport {
            from_uuid: input((d + 1) % spec.inputs),
            to_uuid: uuid.clone(),
            weight: -0.3,
            synapse_type: None,
            frozen: None,
        });
        dead_uuids.push(uuid);
    }
    let outputs_at = spec.hidden;
    neurons.splice(outputs_at..outputs_at, dead_neurons);

    ScaleCreature {
        creature: CreatureExport {
            input: spec.inputs,
            output: spec.outputs,
            neurons,
            synapses,
            semantic_version: None,
            forward_only: true,
            memetic: None,
        },
        live_neurons,
        live_synapses,
        dead_uuids,
    }
}

/// `count` deterministic probes of width `inputs`, values in `[-1, 1]`.
pub fn probes(inputs: usize, count: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Lcg(seed);
    (0..count)
        .map(|_| {
            (0..inputs)
                .map(|_| (rng.next() % 2_001) as f32 / 1_000.0 - 1.0)
                .collect()
        })
        .collect()
}
