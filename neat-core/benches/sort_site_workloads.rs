//! Enclosing workloads of two canonical-sort sites (Issue #1030).
//!
//! `sort_site_workloads/observed_fold/{k}` is `fold_observed_constants` on a
//! valid forward-only creature (1 000 inputs, 1 000 hidden neurons, about 20 000
//! synapses) with `k` observed constant inputs, which orders the observed inputs
//! on every fold step. `unity_remove/{n}` is `remove_neuron` on a creature of
//! about `n` synapses where a second tagged unity-slot holder is merged into the
//! first and the whole synapse list is re-sorted. Uses only public APIs that
//! exist on the base commit, so the same file runs unchanged against it.
//!
//! ```text
//! cargo bench -p neat-core --bench sort_site_workloads
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_core::{
    CreatureExport, NeuronExport, ObservedConstant, SynapseExport, UnitySlot,
    fold_observed_constants, remove_neuron,
};

/// Fixed-seed splitmix64, so every run builds the same weights.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A weight in `[0.01, 0.51)`.
    fn weight(&mut self) -> f64 {
        0.01 + (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 0.5
    }
}

fn neuron(kind: &str, uuid: String, squash: Option<&str>, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid,
        bias,
        squash: squash.map(str::to_string),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: String, to: String, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from,
        to_uuid: to,
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
    }
}

/// Sorts by runtime `(from, to)`, inputs first then neurons in listed order.
fn in_canonical_order(
    inputs: usize,
    neurons: &[NeuronExport],
    synapses: Vec<SynapseExport>,
) -> Vec<SynapseExport> {
    let index = |uuid: &str| -> usize {
        match uuid.strip_prefix("input-") {
            Some(i) => i.parse().expect("input index"),
            None => inputs + neurons.iter().position(|n| n.uuid == uuid).expect("known"),
        }
    };
    let positions: std::collections::HashMap<&str, usize> = neurons
        .iter()
        .enumerate()
        .map(|(p, n)| (n.uuid.as_str(), inputs + p))
        .collect();
    let index =
        |uuid: &str| -> usize { positions.get(uuid).copied().unwrap_or_else(|| index(uuid)) };
    let mut keyed: Vec<_> = synapses
        .into_iter()
        .map(|s| ((index(&s.from_uuid), index(&s.to_uuid)), s))
        .collect();
    keyed.sort_by_key(|(key, _)| *key);
    keyed.into_iter().map(|(_, s)| s).collect()
}

const FOLD_INPUTS: usize = 1_000;
const FOLD_HIDDEN: usize = 1_000;
const FOLD_OUTPUTS: usize = 4;
const FOLD_FAN_IN: usize = 19;

/// 1 000 inputs, 1 000 hidden neurons of 19 input edges and one output edge.
fn fold_creature() -> CreatureExport {
    let mut rng = SplitMix64(0x1030);
    let mut neurons = Vec::new();
    for k in 0..FOLD_HIDDEN {
        neurons.push(neuron("hidden", format!("h-{k}"), Some("IDENTITY"), 0.0));
    }
    for k in 0..FOLD_OUTPUTS {
        neurons.push(neuron("output", format!("out-{k}"), Some("IDENTITY"), 0.0));
    }
    let mut synapses = Vec::new();
    for k in 0..FOLD_HIDDEN {
        for s in 0..FOLD_FAN_IN {
            let i = (k * 7 + s) % FOLD_INPUTS;
            synapses.push(synapse(
                format!("input-{i}"),
                format!("h-{k}"),
                rng.weight(),
                None,
            ));
        }
        synapses.push(synapse(
            format!("h-{k}"),
            format!("out-{}", k % FOLD_OUTPUTS),
            rng.weight(),
            None,
        ));
    }
    let synapses = in_canonical_order(FOLD_INPUTS, &neurons, synapses);
    CreatureExport {
        memetic: None,
        input: FOLD_INPUTS,
        output: FOLD_OUTPUTS,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
    }
}

/// Two tagged slot-0 constants, the neuron to remove (an `IDENTITY` feeding an
/// `IF` output as its condition), and bulk hidden structure of about `n`
/// synapses feeding a second output. The second holder `k0b` feeds `hidden-1`
/// and every tenth bulk neuron, none of which the first holder `k0` feeds.
fn unity_creature(n: usize) -> CreatureExport {
    const INPUTS: usize = 100;
    let bulk = n / 10;
    let mut rng = SplitMix64(0x1030_0001);
    let mut neurons = vec![
        neuron("constant", "k0".into(), None, 0.7),
        neuron("constant", "k0b".into(), None, -0.2),
        neuron("hidden", "hidden-0".into(), Some("IDENTITY"), 0.0),
        neuron("hidden", "hidden-1".into(), Some("IDENTITY"), 0.0),
    ];
    for j in 0..bulk {
        neurons.push(neuron("hidden", format!("b-{j}"), Some("IDENTITY"), 0.0));
    }
    neurons.push(neuron("output", "output-0".into(), Some("IF"), 0.25));
    neurons.push(neuron("output", "output-1".into(), Some("IDENTITY"), 0.0));
    let mut synapses = vec![
        synapse("input-0".into(), "hidden-0".into(), 1.0, None),
        synapse("input-0".into(), "hidden-1".into(), 1.0, None),
        synapse("k0b".into(), "hidden-1".into(), 0.25, None),
        synapse("k0".into(), "output-0".into(), 0.5, Some("negative")),
        synapse("hidden-0".into(), "output-0".into(), 3.0, Some("condition")),
        synapse("hidden-1".into(), "output-0".into(), 2.0, Some("positive")),
    ];
    for j in 0..bulk {
        for s in 0..9 {
            let i = (j * 7 + s) % INPUTS;
            synapses.push(synapse(
                format!("input-{i}"),
                format!("b-{j}"),
                rng.weight(),
                None,
            ));
        }
        synapses.push(synapse(
            format!("b-{j}"),
            "output-1".into(),
            rng.weight(),
            None,
        ));
        if j % 10 == 0 {
            synapses.push(synapse("k0b".into(), format!("b-{j}"), rng.weight(), None));
        }
    }
    let synapses = in_canonical_order(INPUTS, &neurons, synapses);
    CreatureExport {
        memetic: None,
        input: INPUTS,
        output: 2,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
    }
}

fn slots() -> Vec<UnitySlot> {
    ["k0", "k0b"]
        .iter()
        .map(|uuid| UnitySlot {
            uuid: (*uuid).to_string(),
            slot: 0,
        })
        .collect()
}

fn bench_sort_site_workloads(c: &mut Criterion) {
    let mut group = c.benchmark_group("sort_site_workloads");
    group.sample_size(10);

    let creature = fold_creature();
    for k in [10usize, 100, 1_000] {
        let observed: Vec<ObservedConstant> = (0..k)
            .map(|input| ObservedConstant { input, value: 0.5 })
            .collect();
        let fold = fold_observed_constants(&creature, &observed).expect("the fold is accepted");
        assert!(
            fold.changed(),
            "observed inputs must fold, so the observed-input ordering is reached"
        );
        group.bench_with_input(BenchmarkId::new("observed_fold", k), &observed, |b, o| {
            b.iter(|| fold_observed_constants(&creature, o).expect("fold"));
        });
    }

    for n in [1_000usize, 10_000, 100_000] {
        let creature = unity_creature(n);
        let slots = slots();
        let removal = remove_neuron(&creature, "hidden-0", 1.5, &slots, || {
            "unity-constant-0".to_string()
        })
        .expect("the removal is accepted")
        .expect("the removal is applied");
        assert!(
            !removal.creature.neurons.iter().any(|x| x.uuid == "k0b"),
            "the second holder must be merged into the first"
        );
        group.bench_with_input(BenchmarkId::new("unity_remove", n), &creature, |b, c| {
            b.iter(|| {
                remove_neuron(c, "hidden-0", 1.5, &slots, || {
                    "unity-constant-0".to_string()
                })
                .expect("removal")
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_sort_site_workloads);
criterion_main!(benches);
