//! The retained-synapse filter in `drop_saturated_inputs`, before and after
//! (Issue #1031).
//!
//! Group `saturated_input_drop/filter/{before|after}/{n}/{density}` times the
//! affected operation alone: keeping the synapses whose index is not in the
//! sorted drop list (repeats allowed). `before` tests each index with `binary_search_by_key`;
//! `after` walks a monotonic cursor over the drop list. `n` is the synapse count
//! (100 to 100 000) and `density` is `none`, `single`, `1pct`, `10pct`, `50pct`
//! or `all`. The drop indices come from a fixed-seed SplitMix64 and are identical
//! for both forms; each case asserts once, outside timing, that both forms return
//! equal vectors.
//!
//! Group `saturated_input_drop/enclosing/{n}/{density}` times the whole public
//! `drop_saturated_inputs` call (proof, filter, cascade and frozen check) on a
//! creature of 100 inputs and `n / 100` hidden ReLU neurons, each reading 99
//! inputs. A saturated neuron (bias -1000) loses 98 inward edges; `single` adds
//! one extra neuron that loses exactly one. Each case asserts the expected drop
//! count outside timing, so a fixture that stops saturating fails loud. The
//! enclosing group uses only public APIs present on the base commit, so the same
//! file runs unchanged against it: save a baseline on the base source, then
//! compare on the change.
//!
//! `report_memory` runs before Criterion starts and prints a Markdown table of
//! allocations and peak bytes for filter-before, filter-after and the enclosing
//! call, measured with a counting global allocator.
//!
//! ```text
//! cargo bench -p neat-core --bench saturated_input_drop
//! cargo bench -p neat-core --bench saturated_input_drop -- --save-baseline before   # on the base source
//! cargo bench -p neat-core --bench saturated_input_drop -- --baseline before        # on the change
//! ```
//!
//! Opt-in only (`harness = false`); timings are indicative and nothing gates on
//! them.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_core::{
    CreatureExport, NeuronExport, ObservedRange, SynapseExport, drop_saturated_inputs,
};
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
const FILTER_DENSITIES: [&str; 6] = ["none", "single", "1pct", "10pct", "50pct", "all"];
const ENCLOSING_DENSITIES: [&str; 5] = ["none", "single", "10pct", "50pct", "all"];
const INPUTS: usize = 100;
const READ_PER_NEURON: usize = INPUTS - 1;

/// Fixed-seed splitmix64, so every run builds the same fixtures.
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

/// `k` distinct values of `0..n`, ascending (partial Fisher-Yates, then sort).
fn sample_sorted(rng: &mut SplitMix64, n: usize, k: usize) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = i + rng.below(n - i);
        pool.swap(i, j);
    }
    let mut picked = pool[..k].to_vec();
    picked.sort_unstable();
    picked
}

fn synapse(from: String, to: String, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from,
        to_uuid: to,
        weight,
        synapse_type: None,
        frozen: None,
    }
}

fn neuron(kind: &str, uuid: String, squash: &str, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid,
        bias,
        squash: Some(squash.to_string()),
        tags: None,
        frozen: None,
    }
}

// ---------------------------------------------------------------- filter ---

/// The drop list for a density: ascending, as production builds it (repeats are allowed there; this one has none).
fn drops_for(n: usize, density: &str) -> Vec<(usize, bool)> {
    let mut rng = SplitMix64(0x1031_D120_0000_0000 ^ n as u64);
    let k = match density {
        "none" => 0,
        "single" => 1,
        "1pct" => (n / 100).max(1),
        "10pct" => n / 10,
        "50pct" => n / 2,
        "all" => n,
        other => panic!("unknown density {other}"),
    };
    let indices = if density == "single" {
        vec![n / 2]
    } else {
        sample_sorted(&mut rng, n, k)
    };
    indices.into_iter().map(|i| (i, true)).collect()
}

fn filter_synapses(n: usize) -> Vec<SynapseExport> {
    let mut rng = SplitMix64(0x1031_5EED);
    (0..n)
        .map(|i| {
            synapse(
                format!("s-from-{i}"),
                format!("s-to-{i}"),
                (rng.below(2000) as f64 - 1000.0) / 1000.0,
            )
        })
        .collect()
}

fn filter_before(synapses: &[SynapseExport], drops: &[(usize, bool)]) -> Vec<SynapseExport> {
    synapses
        .iter()
        .enumerate()
        .filter(|(i, _)| drops.binary_search_by_key(i, |&(d, _)| d).is_err())
        .map(|(_, s)| s.clone())
        .collect::<Vec<_>>()
}

fn filter_after(synapses: &[SynapseExport], drops: &[(usize, bool)]) -> Vec<SynapseExport> {
    let mut pending = drops.iter().map(|&(d, _)| d).peekable();
    synapses
        .iter()
        .enumerate()
        .filter(|&(i, _)| {
            let mut dropped = false;
            while pending.next_if_eq(&i).is_some() {
                dropped = true;
            }
            !dropped
        })
        .map(|(_, s)| s.clone())
        .collect::<Vec<_>>()
}

fn same_rows(a: &[SynapseExport], b: &[SynapseExport]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.from_uuid == y.from_uuid
                && x.to_uuid == y.to_uuid
                && x.weight.to_bits() == y.weight.to_bits()
        })
}

// ------------------------------------------------------------- enclosing ---

struct Enclosing {
    creature: CreatureExport,
    ranges: Vec<ObservedRange>,
    expected_drops: usize,
}

fn enclosing_fixture(n: usize, density: &str) -> Enclosing {
    let hidden = n / INPUTS;
    let saturated_count = match density {
        "none" | "single" => 0,
        "10pct" => (hidden * 10).div_ceil(100),
        "50pct" => (hidden * 50).div_ceil(100),
        "all" => hidden,
        other => panic!("unknown density {other}"),
    };
    let mut rng = SplitMix64(0x1031_E7C1_0000_0000 ^ n as u64);
    let mut saturated = vec![false; hidden];
    for i in sample_sorted(&mut rng, hidden, saturated_count) {
        saturated[i] = true;
    }
    let pair = density == "single";

    let mut neurons: Vec<NeuronExport> = (0..hidden)
        .map(|h| {
            let bias = if saturated[h] { -1000.0 } else { 1000.0 };
            neuron("hidden", format!("h-{h}"), "ReLU", bias)
        })
        .collect();
    if pair {
        neurons.push(neuron("hidden", "pair".to_string(), "ReLU", -10.0));
    }
    neurons.push(neuron("output", "output-0".to_string(), "IDENTITY", 0.0));

    // Edges grouped by source input, then each hidden neuron's edge to the output.
    let mut synapses = Vec::with_capacity(INPUTS * hidden + 3);
    for i in 0..READ_PER_NEURON {
        for h in 0..hidden {
            synapses.push(synapse(format!("input-{i}"), format!("h-{h}"), 1.0));
        }
        if pair && i < 2 {
            synapses.push(synapse(format!("input-{i}"), "pair".to_string(), 1.0));
        }
    }
    for h in 0..hidden {
        synapses.push(synapse(format!("h-{h}"), "output-0".to_string(), 1.0));
    }
    if pair {
        synapses.push(synapse("pair".to_string(), "output-0".to_string(), 1.0));
    }

    // Canonical forward order: by runtime (from, to) index.
    let positions: HashMap<String, usize> = neurons
        .iter()
        .enumerate()
        .map(|(p, nr)| (nr.uuid.clone(), INPUTS + p))
        .collect();
    let index = |uuid: &str| -> usize {
        match uuid.strip_prefix("input-") {
            Some(i) => i.parse().expect("input index"),
            None => positions[uuid],
        }
    };
    synapses.sort_by_cached_key(|s| (index(&s.from_uuid), index(&s.to_uuid)));

    let creature = CreatureExport {
        memetic: None,
        input: INPUTS,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
    };
    let ranges = (0..INPUTS)
        .map(|i| ObservedRange {
            uuid: format!("input-{i}"),
            min: 0.0,
            max: 1.0,
        })
        .collect();
    let expected_drops = match density {
        "single" => 1,
        _ => (READ_PER_NEURON - 1) * saturated_count,
    };
    Enclosing {
        creature,
        ranges,
        expected_drops,
    }
}

/// Run the public call and return how many synapses it removed.
fn run_enclosing(e: &Enclosing) -> usize {
    let out = drop_saturated_inputs(&e.creature, &e.ranges).expect("drop_saturated_inputs");
    e.creature.synapses.len() - out.creature.synapses.len()
}

// ---------------------------------------------------------------- measure ---

/// Allocation count and peak bytes above the starting level for one call of
/// `run`; fixtures are built before the counters reset.
fn measure<T>(run: impl FnOnce() -> T) -> (usize, usize) {
    let base = CURRENT.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    PEAK.store(base, Relaxed);
    let out = run();
    let allocs = ALLOCS.load(Relaxed);
    let peak = PEAK.load(Relaxed).saturating_sub(base);
    black_box(&out);
    (allocs, peak)
}

fn report_memory(_c: &mut Criterion) {
    println!("| operation | n | density | allocations | peak bytes |");
    println!("|---|---|---|---|---|");
    for n in SIZES {
        let synapses = filter_synapses(n);
        for density in FILTER_DENSITIES {
            let drops = drops_for(n, density);
            let (a, p) = measure(|| filter_before(&synapses, &drops));
            println!("| filter-before | {n} | {density} | {a} | {p} |");
            let (a, p) = measure(|| filter_after(&synapses, &drops));
            println!("| filter-after | {n} | {density} | {a} | {p} |");
        }
        for density in ENCLOSING_DENSITIES {
            let e = enclosing_fixture(n, density);
            let (a, p) = measure(|| drop_saturated_inputs(&e.creature, &e.ranges));
            println!("| enclosing | {n} | {density} | {a} | {p} |");
        }
    }
    println!();
}

// ------------------------------------------------------------------ bench ---

fn bench_filter(c: &mut Criterion) {
    let mut group = c.benchmark_group("saturated_input_drop/filter");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(2));
    group.warm_up_time(Duration::from_millis(500));
    for n in SIZES {
        let synapses = filter_synapses(n);
        for density in FILTER_DENSITIES {
            let drops = drops_for(n, density);
            assert!(
                same_rows(
                    &filter_before(&synapses, &drops),
                    &filter_after(&synapses, &drops)
                ),
                "filter {n}/{density}: before and after disagree"
            );
            let id = format!("{n}/{density}");
            group.bench_with_input(BenchmarkId::new("before", &id), &drops, |b, d| {
                b.iter(|| black_box(filter_before(&synapses, d)));
            });
            group.bench_with_input(BenchmarkId::new("after", &id), &drops, |b, d| {
                b.iter(|| black_box(filter_after(&synapses, d)));
            });
        }
    }
    group.finish();
}

fn bench_enclosing(c: &mut Criterion) {
    let mut group = c.benchmark_group("saturated_input_drop/enclosing");
    group.warm_up_time(Duration::from_millis(500));
    for n in SIZES {
        group.sample_size(if n >= 10_000 { 10 } else { 20 });
        for density in ENCLOSING_DENSITIES {
            let e = enclosing_fixture(n, density);
            assert_eq!(
                run_enclosing(&e),
                e.expected_drops,
                "enclosing {n}/{density}: unexpected number of dropped synapses"
            );
            group.bench_with_input(BenchmarkId::new(n.to_string(), density), &e, |b, e| {
                b.iter(|| black_box(drop_saturated_inputs(&e.creature, &e.ranges)));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, report_memory, bench_filter, bench_enclosing);
criterion_main!(benches);
