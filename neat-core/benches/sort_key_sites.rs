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
//! Each group also times `keys_only/{n}`: the cost of building the keys alone
//! (for `unity_resort` the index map plus the `n` keys, for
//! `observed_inputs_sort` parsing the `n` keys). Before criterion starts, two
//! Markdown tables of allocation counts and peak bytes per sort call (clone
//! excluded), one per group, are printed to stderr, measured with a counting
//! global allocator.
//!
//! ```text
//! cargo bench -p neat-core --bench sort_key_sites
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use neat_core::{CreatureExport, NeuronExport, SynapseExport, parse_synapse_type};
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded unchanged to `System`; the counters only
// observe sizes and never touch the returned memory.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract, which is
        // exactly `System`'s.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCS.fetch_add(1, Relaxed);
            let now = CURRENT.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Relaxed);
        // SAFETY: `ptr` and `layout` come from a matching `alloc` above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged under the caller's `realloc` contract.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            ALLOCS.fetch_add(1, Relaxed);
            if new_size >= layout.size() {
                let now =
                    CURRENT.fetch_add(new_size - layout.size(), Relaxed) + new_size - layout.size();
                PEAK.fetch_max(now, Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Relaxed);
            }
        }
        out
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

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

/// Build the index map and the `n` keys alone (no sort), as `unity_resort`
/// does before sorting.
fn unity_keys(creature: &CreatureExport) -> Vec<(usize, usize, u8)> {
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
    creature
        .synapses
        .iter()
        .map(|s| (index(&s.from_uuid), index(&s.to_uuid), role_rank(s)))
        .collect()
}

/// Allocation count and peak bytes above the starting level for one call of
/// `run` on `input`; the caller's clone is made before the counters reset.
fn measure<T>(input: T, run: impl FnOnce(&mut T)) -> (usize, usize) {
    let mut input = input;
    let base = CURRENT.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    PEAK.store(base, Relaxed);
    run(&mut input);
    let allocs = ALLOCS.load(Relaxed);
    let peak = PEAK.load(Relaxed).saturating_sub(base);
    black_box(&input);
    (allocs, peak)
}

fn report_memory(_c: &mut Criterion) {
    eprintln!("unity_resort");
    eprintln!("| variant | order | n | allocations | peak bytes |");
    eprintln!("|---|---|---|---|---|");
    for n in SIZES {
        let shuffled = fixture(n);
        for order in ORDERS {
            for form in FORMS {
                let c = ordered(&shuffled, order);
                let (allocs, peak) = measure(c, |c| unity_resort(c, form));
                eprintln!("| {} | {order} | {n} | {allocs} | {peak} |", form.name());
            }
        }
    }
    eprintln!();
    eprintln!("observed_inputs_sort");
    eprintln!("| variant | n | allocations | peak bytes |");
    eprintln!("|---|---|---|---|");
    for n in OBSERVED_SIZES {
        let uuids = observed_uuids(n);
        for form in FORMS {
            let base: Vec<(&String, f64)> = uuids.iter().map(|u| (u, 1.0)).collect();
            let (allocs, peak) = measure(base, |v| observed_sort(v, form));
            eprintln!("| {} | {n} | {allocs} | {peak} |", form.name());
        }
    }
    eprintln!();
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
        group.bench_with_input(BenchmarkId::new("keys_only", n), &shuffled, |b, c| {
            b.iter(|| black_box(unity_keys(c)));
        });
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

/// The shuffled `input-{i}` uuids for `n` observed inputs.
fn observed_uuids(n: usize) -> Vec<String> {
    let mut rng = SplitMix64(0x0B5E_0000 + n as u64);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    order.iter().map(|i| format!("input-{i}")).collect()
}

fn bench_observed_inputs(c: &mut Criterion) {
    let mut group = c.benchmark_group("observed_inputs_sort");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(2));
    group.warm_up_time(Duration::from_millis(500));
    for n in OBSERVED_SIZES {
        group.throughput(Throughput::Elements(n as u64));
        let uuids = observed_uuids(n);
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
        group.bench_with_input(BenchmarkId::new("keys_only", n), &base, |bch, base| {
            bch.iter(|| {
                let keys: Vec<Option<usize>> = base
                    .iter()
                    .map(|(uuid, _)| uuid.trim_start_matches("input-").parse::<usize>().ok())
                    .collect();
                black_box(keys)
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    report_memory,
    bench_unity_resort,
    bench_observed_inputs
);
criterion_main!(benches);
