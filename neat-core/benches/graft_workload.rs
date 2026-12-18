//! Enclosing graft workload on large bases (Issue #1030).
//!
//! `graft_workload/single_graft/{n}` is one `graft_if_node` on a valid
//! forward-only base of about `n` synapses; `repeated_small_grafts/{n}` is ten
//! successive grafts, each on the previous result, as `graft_if_tree` runs them.
//! Uses only the public graft API, so it runs unchanged against any revision.
//!
//! ```text
//! cargo bench -p neat-core --bench graft_workload
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_core::{
    CreatureExport, IfNodeSpec, NeuronExport, SynapseExport, graft_if_node,
    validate_creature_topology,
};

const INPUTS: usize = 100;
const OUTPUTS: usize = 4;
const FAN_IN: usize = 9;

/// A valid forward-only creature of `n` synapses (`n / 10` hidden neurons, each
/// with nine input edges and one output edge) in canonical `(from, to)` order.
fn base(n: usize) -> CreatureExport {
    let hidden = n / (FAN_IN + 1);
    let mut neurons = Vec::with_capacity(hidden + OUTPUTS);
    for k in 0..hidden {
        neurons.push(NeuronExport {
            id: None,
            neuron_type: "hidden".to_string(),
            uuid: format!("h-{k}"),
            bias: 0.0,
            squash: Some("IDENTITY".to_string()),
            tags: None,
            frozen: None,
        });
    }
    for k in 0..OUTPUTS {
        neurons.push(NeuronExport {
            id: None,
            neuron_type: "output".to_string(),
            uuid: format!("out-{k}"),
            bias: 0.0,
            squash: Some("IDENTITY".to_string()),
            tags: None,
            frozen: None,
        });
    }
    // (from index, to index, synapse): hidden k is neuron index INPUTS + k.
    let mut edges: Vec<(usize, usize, SynapseExport)> = Vec::with_capacity(n);
    let mut push = |from: usize, to: usize, from_uuid: String, to_uuid: String| {
        edges.push((
            from,
            to,
            SynapseExport {
                from_uuid,
                to_uuid,
                weight: 0.01,
                synapse_type: None,
                frozen: None,
            },
        ));
    };
    for k in 0..hidden {
        for s in 0..FAN_IN {
            let i = (k * 7 + s) % INPUTS;
            push(i, INPUTS + k, format!("input-{i}"), format!("h-{k}"));
        }
        let o = k % OUTPUTS;
        push(
            INPUTS + k,
            INPUTS + hidden + o,
            format!("h-{k}"),
            format!("out-{o}"),
        );
    }
    edges.sort_by_key(|e| (e.0, e.1));
    let creature = CreatureExport {
        memetic: None,
        input: INPUTS,
        output: OUTPUTS,
        neurons,
        synapses: edges.into_iter().map(|e| e.2).collect(),
        semantic_version: None,
        forward_only: true,
    };
    validate_creature_topology(&creature).expect("the base creature must be valid");
    creature
}

fn spec(i: usize) -> IfNodeSpec {
    IfNodeSpec::new(format!("g-{i}"), 0.0)
        .with_condition("input-0", 1.0)
        .with_positive("input-1", 1.0)
        .with_negative("input-2", 1.0)
        .with_target(format!("out-{}", i % OUTPUTS), 0.5)
}

fn bench_graft_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("graft_workload");
    group.sample_size(10);
    for n in [10_000usize, 100_000] {
        let creature = base(n);
        group.bench_with_input(BenchmarkId::new("single_graft", n), &creature, |b, c| {
            let s = spec(0);
            b.iter(|| graft_if_node(c, &s).expect("graft"));
        });
        group.bench_with_input(
            BenchmarkId::new("repeated_small_grafts", n),
            &creature,
            |b, c| {
                b.iter_batched(
                    || (0..10).map(spec).collect::<Vec<_>>(),
                    |specs| {
                        let mut current = c.clone();
                        for s in &specs {
                            current = graft_if_node(&current, s).expect("graft");
                        }
                        current
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_graft_workload);
criterion_main!(benches);
