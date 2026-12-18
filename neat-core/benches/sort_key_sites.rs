//! Two further `sort_by_key` sites, before (`sort_by_key`) against after
//! (`sort_by_cached_key`) with the identical key closure (Issue #1030).
//!
//! Group `unity_resort` times the unity-constant merge re-sort
//! (`compact_unity_constant.rs`), ids `before/{order}/{n}` and
//! `after/{order}/{n}`; the index map is built inside the timed closure, as
//! production does. Group `observed_inputs_sort` times the observed-input
//! ordering in constant folding (`compact_constant_fold.rs`), ids `before/{n}`
//! and `after/{n}`. The clone is excluded from every timing. Each fixture
//! asserts at setup that both forms give the identical ordered result.
//!
//! ```text
//! cargo bench -p neat-core --bench sort_key_sites
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use neat_core::{CreatureExport, NeuronExport, SynapseExport, parse_synapse_type};
use std::collections::HashMap;
use std::time::Duration;

const SIZES: [usize; 4] = [100, 1_000, 10_000, 100_000];
const ORDERS: [&str; 2] = ["nearly_sorted", "shuffled"];
const OBSERVED_SIZES: [usize; 4] = [1, 10, 100, 1_000];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn role_rank(s: &SynapseExport) -> u8 {
    parse_synapse_type(s.synapse_type.as_deref()) as u8
}

/// Which sort form to run.
#[derive(Clone, Copy)]
enum Form {
    Before,
    After,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Form::Before => "before",
            Form::After => "after",
        }
    }
}

const FORMS: [Form; 2] = [Form::Before, Form::After];

/// Unity-constant merge re-sort, key copied verbatim from
/// `neat-core/src/compact_unity_constant.rs` (~lines 655-673): the runtime map
/// is built, then the synapses are sorted by `(index(from), index(to), role)`.
fn unity_resort(creature: &mut CreatureExport, form: Form) {
    let input = creature.input;
    let runtime: HashMap<String, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(position, neuron)| (neuron.uuid.clone(), input + position))
        .collect();
    let index = |uuid: &str| -> usize {
        uuid.strip_prefix("input-")
            .and_then(|i| i.parse::<usize>().ok())
            .filter(|&i| i < input)
            .or_else(|| runtime.get(uuid).copied())
            .unwrap_or(usize::MAX)
    };
    match form {
        Form::Before => creature
            .synapses
            .sort_by_key(|s| (index(&s.from_uuid), index(&s.to_uuid), role_rank(s))),
        Form::After => creature
            .synapses
            .sort_by_cached_key(|s| (index(&s.from_uuid), index(&s.to_uuid), role_rank(s))),
    }
}

fn neuron(neuron_type: &str, uuid: String) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid,
        bias: 0.0,
        squash: Some("IDENTITY".to_string()),
        tags: None,
        frozen: None,
    }
}

/// A shuffled creature of `n` synapses: 100 inputs, one constant `c-0` listed
/// first, `n / 10` hidden `h-{k}` and 10 outputs.
fn fixture(n: usize) -> CreatureExport {
    let mut rng = SplitMix64(0x1030_5171_C0DE_0001);
    let input = 100usize;
    let hidden = (n / 10).max(10);
    let output = 10usize;
    let mut neurons = vec![neuron("constant", "c-0".to_string())];
    neurons.extend((0..hidden).map(|k| neuron("hidden", format!("h-{k}"))));
    neurons.extend((0..output).map(|k| neuron("output", format!("o-{k}"))));
    let source = |idx: usize| -> String {
        if idx < input {
            format!("input-{idx}")
        } else {
            format!("h-{}", idx - input)
        }
    };
    let target = |idx: usize| -> String {
        if idx < hidden {
            format!("h-{idx}")
        } else {
            format!("o-{}", idx - hidden)
        }
    };
    let synapses = (0..n)
        .map(|_| {
            let from = rng.below(input + hidden);
            let to = rng.below(hidden + output);
            let synapse_type = match rng.below(10) {
                0 => Some("condition".to_string()),
                1 => Some("positive".to_string()),
                2 => Some("negative".to_string()),
                _ => None,
            };
            SynapseExport {
                from_uuid: source(from),
                to_uuid: target(to),
                weight: (rng.below(2000) as f64 - 1000.0) / 1000.0,
                synapse_type,
                frozen: None,
            }
        })
        .collect();
    CreatureExport {
        memetic: None,
        input,
        output,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
    }
}

fn ordered(shuffled: &CreatureExport, order: &str) -> CreatureExport {
    let mut c = shuffled.clone();
    if order == "shuffled" {
        return c;
    }
    assert_eq!(order, "nearly_sorted");
    unity_resort(&mut c, Form::Before);
    // Mimic the merge: ~1% of rows have `from_uuid` rewritten to the first
    // constant, which sorts near the start of the list.
    let mut rng = SplitMix64(0x5EED_1030);
    let len = c.synapses.len();
    for _ in 0..(len / 100).max(1) {
        let i = rng.below(len);
        c.synapses[i].from_uuid = "c-0".to_string();
    }
    c
}

type Row = (String, String, Option<String>, u64);

fn rows(c: &CreatureExport) -> Vec<Row> {
    c.synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.clone(),
                s.to_uuid.clone(),
                s.synapse_type.clone(),
                s.weight.to_bits(),
            )
        })
        .collect()
}

fn bench_unity_resort(c: &mut Criterion) {
    let mut group = c.benchmark_group("unity_resort");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(2));
    group.warm_up_time(Duration::from_millis(500));
    for n in SIZES {
        group.throughput(Throughput::Elements(n as u64));
        let shuffled = fixture(n);
        for order in ORDERS {
            let creature = ordered(&shuffled, order);
            let mut b = creature.clone();
            let mut a = creature.clone();
            unity_resort(&mut b, Form::Before);
            unity_resort(&mut a, Form::After);
            assert_eq!(rows(&b), rows(&a), "unity_resort {order}/{n} disagree");
            for form in FORMS {
                group.bench_with_input(
                    BenchmarkId::new(format!("{}/{order}", form.name()), n),
                    &creature,
                    |bch, creature| {
                        bch.iter_batched(
                            || creature.clone(),
                            |mut c| {
                                unity_resort(&mut c, form);
                                c
                            },
                            BatchSize::LargeInput,
                        );
                    },
                );
            }
        }
    }
    group.finish();
}

/// Observed-input ordering, key copied verbatim from
/// `neat-core/src/compact_constant_fold.rs` (~lines 813-826).
fn observed_sort(inputs: &mut [(&String, f64)], form: Form) {
    match form {
        Form::Before => {
            inputs.sort_by_key(|(uuid, _)| uuid.trim_start_matches("input-").parse::<usize>().ok())
        }
        Form::After => inputs.sort_by_cached_key(|(uuid, _)| {
            uuid.trim_start_matches("input-").parse::<usize>().ok()
        }),
    }
}

fn bench_observed_inputs(c: &mut Criterion) {
    let mut group = c.benchmark_group("observed_inputs_sort");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(2));
    group.warm_up_time(Duration::from_millis(500));
    for n in OBSERVED_SIZES {
        group.throughput(Throughput::Elements(n as u64));
        let mut rng = SplitMix64(0x0B5E_0000 + n as u64);
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let uuids: Vec<String> = order.iter().map(|i| format!("input-{i}")).collect();
        let base: Vec<(&String, f64)> = uuids.iter().map(|u| (u, 1.0)).collect();
        let mut b = base.clone();
        let mut a = base.clone();
        observed_sort(&mut b, Form::Before);
        observed_sort(&mut a, Form::After);
        assert_eq!(b, a, "observed_inputs_sort {n} disagree");
        for form in FORMS {
            group.bench_with_input(BenchmarkId::new(form.name(), n), &base, |bch, base| {
                bch.iter_batched(
                    || base.clone(),
                    |mut v| {
                        observed_sort(&mut v, form);
                        v
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_unity_resort, bench_observed_inputs);
criterion_main!(benches);
