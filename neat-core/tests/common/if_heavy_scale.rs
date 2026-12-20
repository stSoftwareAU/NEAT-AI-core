//! A deterministic `IF`-heavy creature at fleet size (NEAT-AI#4281, #4283).
//!
//! The fleet's production creatures carry ~13k neurons, ~9k of them `IF`, and
//! ~64k synapses. Cleanup's `IF` repair used to scan every synapse once per
//! `IF`, so this is the shape that makes that cost visible. Shared by the
//! timing bench (`benches/if_repair_cleanup.rs`) and the size-class test in
//! `tests/prune_cleanup_if_heavy.rs`, so the shape timed is the shape tested.
//!
//! Included by path (`#[path = "common/if_heavy_scale.rs"] mod if_heavy_scale;`)
//! rather than through `common/mod.rs`, so no target compiles a helper it does
//! not use.
//!
//! # Shape
//!
//! Inputs, then `hidden` TANH neurons, then `ifs` `IF` neurons, then the
//! outputs, all forward-only:
//!
//! - `hidden-i` reads three distinct inputs and feeds `output-(i % outputs)`.
//! - `if-k` reads a `condition` from an input or a hidden neuron (so the
//!   condition varies with the record and no `IF` is statically decided), a
//!   `positive` and a `negative` arm from hidden neurons or earlier `IF`s, and
//!   feeds `output-(k % outputs)`.
//! - `extra_arms` further arm edges land on random `IF`s, never repeating a
//!   `(from, to, role)` key.
//! - `broken` `IF`s (every `broken_stride`-th one) are built without their
//!   negative arm, so cleanup has a repair to make on each of them.
//! - `decided` `IF`s (every `decided_stride`-th one) read their condition from
//!   the one constant, `constant-one` (bias `1`, listed first), so the
//!   condition sum is that edge's weight on every record and the `Rewrite`
//!   policy flattens each of them: to its positive branch when the weight is
//!   positive, else to its negative one.
//!
//! Every weight has magnitude in `[0.05, 0.5]`, so no edge is a zero-weight
//! candidate and no neuron is constant.

use std::collections::HashSet;

use neat_core::{CreatureExport, NeuronExport, SynapseExport};

/// How an `IF`-heavy creature is built.
#[derive(Debug, Clone, Copy)]
pub struct IfHeavySpec {
    pub inputs: usize,
    pub hidden: usize,
    pub ifs: usize,
    pub outputs: usize,
    pub extra_arms: usize,
    /// `0` builds every `IF` whole; `n` drops the negative arm of every
    /// `n`-th `IF`.
    pub broken_stride: usize,
    /// `0` builds every condition to vary; `n` makes every `n`-th `IF` read
    /// its condition from `constant-one`, so its branch is decided.
    pub decided_stride: usize,
    pub seed: u64,
}

/// The fleet size class: 13,010 listed neurons (9,000 `IF`) and 64,000
/// synapses, against a fleet production creature's 13,284 neurons (9,110
/// `IF`) and 64,300 synapses.
pub const FLEET_SCALE: IfHeavySpec = IfHeavySpec {
    inputs: 200,
    hidden: 4_000,
    ifs: 9_000,
    outputs: 10,
    extra_arms: 12_000,
    broken_stride: 0,
    decided_stride: 0,
    seed: 0x4281,
};

/// [`FLEET_SCALE`] with every tenth `IF` missing its negative arm: 900 repairs.
pub const FLEET_SCALE_BROKEN: IfHeavySpec = IfHeavySpec {
    broken_stride: 10,
    ..FLEET_SCALE
};

/// [`FLEET_SCALE`] with every third `IF` decided by `constant-one`: 3,000
/// flattens under the `Rewrite` policy, plus the listed constant.
pub const FLEET_SCALE_DECIDED: IfHeavySpec = IfHeavySpec {
    decided_stride: 3,
    ..FLEET_SCALE
};

/// The constant a decided `IF`'s condition reads.
pub const DECIDING_CONSTANT: &str = "constant-one";

/// Whether `spec` builds the `k`-th `IF` with a decided condition.
pub fn is_decided(spec: &IfHeavySpec, k: usize) -> bool {
    spec.decided_stride != 0 && k % spec.decided_stride == 0
}

/// A splitmix64 stream: deterministic and dependency-free.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    /// A weight with magnitude in `[0.05, 0.5]` and a random sign.
    fn weight(&mut self) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let magnitude = 0.05 + 0.45 * unit;
        if self.next_u64() & 1 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

fn neuron(neuron_type: &str, uuid: String, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid,
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

/// Build the creature `spec` describes.
pub fn build(spec: &IfHeavySpec) -> CreatureExport {
    let mut rng = Rng(spec.seed);
    let input = |i: usize| format!("input-{i}");
    let hidden = |i: usize| format!("hidden-{i}");
    let if_uuid = |k: usize| format!("if-{k}");
    let output = |o: usize| format!("output-{o}");

    let mut neurons = Vec::with_capacity(1 + spec.hidden + spec.ifs + spec.outputs);
    if spec.decided_stride != 0 {
        let mut constant = neuron("constant", DECIDING_CONSTANT.to_string(), "IDENTITY", 1.0);
        constant.squash = None;
        neurons.push(constant);
    }
    for i in 0..spec.hidden {
        neurons.push(neuron("hidden", hidden(i), "TANH", 0.01 * (i % 7) as f64));
    }
    for k in 0..spec.ifs {
        neurons.push(neuron("hidden", if_uuid(k), "IF", 0.0));
    }
    for o in 0..spec.outputs {
        neurons.push(neuron("output", output(o), "IDENTITY", 0.0));
    }

    let mut synapses = Vec::new();
    let mut keys: HashSet<(String, String, &'static str)> = HashSet::new();
    let mut push = |rng: &mut Rng, from: String, to: String, role: Option<&'static str>| -> bool {
        if !keys.insert((from.clone(), to.clone(), role.unwrap_or("standard"))) {
            return false;
        }
        synapses.push(SynapseExport {
            from_uuid: from,
            to_uuid: to,
            weight: rng.weight(),
            synapse_type: role.map(str::to_string),
            frozen: None,
        });
        true
    };

    for i in 0..spec.hidden {
        let mut added = 0;
        while added < 3 {
            let source = input(rng.below(spec.inputs));
            if push(&mut rng, source, hidden(i), None) {
                added += 1;
            }
        }
    }

    // An arm source: a hidden neuron, or an `IF` listed before `k`.
    let arm_source = |rng: &mut Rng, k: usize| -> String {
        let pick = rng.below(spec.hidden + k);
        if pick < spec.hidden {
            hidden(pick)
        } else {
            if_uuid(pick - spec.hidden)
        }
    };

    for k in 0..spec.ifs {
        let condition = if is_decided(spec, k) {
            DECIDING_CONSTANT.to_string()
        } else if rng.below(2) == 0 {
            input(rng.below(spec.inputs))
        } else {
            hidden(rng.below(spec.hidden))
        };
        push(&mut rng, condition, if_uuid(k), Some("condition"));
        while !{
            let source = arm_source(&mut rng, k);
            push(&mut rng, source, if_uuid(k), Some("positive"))
        } {}
        let broken = spec.broken_stride != 0 && k % spec.broken_stride == 0;
        if !broken {
            while !{
                let source = arm_source(&mut rng, k);
                push(&mut rng, source, if_uuid(k), Some("negative"))
            } {}
        }
    }

    let mut added = 0;
    while added < spec.extra_arms {
        let k = rng.below(spec.ifs);
        if spec.broken_stride != 0 && k % spec.broken_stride == 0 {
            // Leave the broken `IF`s short of a negative arm, and keep their
            // shape simple: one positive arm.
            continue;
        }
        let role = if rng.below(2) == 0 {
            "positive"
        } else {
            "negative"
        };
        let source = arm_source(&mut rng, k);
        if push(&mut rng, source, if_uuid(k), Some(role)) {
            added += 1;
        }
    }

    for i in 0..spec.hidden {
        push(&mut rng, hidden(i), output(i % spec.outputs), None);
    }
    for k in 0..spec.ifs {
        push(&mut rng, if_uuid(k), output(k % spec.outputs), None);
    }

    CreatureExport {
        input: spec.inputs,
        output: spec.outputs,
        neurons,
        synapses,
        semantic_version: Some("4.0.0".to_string()),
        forward_only: true,
        memetic: None,
    }
}

/// Count the `IF` neurons a creature lists.
pub fn if_count(creature: &CreatureExport) -> usize {
    creature
        .neurons
        .iter()
        .filter(|n| n.squash.as_deref() == Some("IF"))
        .count()
}
