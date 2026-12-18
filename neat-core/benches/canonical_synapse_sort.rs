//! Canonical synapse sort: before (`sort_by_key`) against after
//! (`sort_by_cached_key`, Issue #1030).
//!
//! `reference_sort` is the pre-change implementation kept verbatim. Group
//! `canonical_sort` times `before/{order}/{n}` and `after/{order}/{n}` over a
//! deterministic synthetic creature (clone excluded from the timing), plus
//! `keys_only/{n}`, the cost of building the index map and the `n` keys alone.
//! Before criterion starts, a Markdown table of allocation counts and peak bytes
//! per sort call is printed to stderr, measured with a counting global
//! allocator.
//!
//! ```text
//! cargo bench -p neat-core --bench canonical_synapse_sort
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
const ORDERS: [&str; 4] = ["sorted", "nearly_sorted", "reversed", "shuffled"];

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

/// The pre-change implementation, verbatim.
fn reference_sort(creature: &mut CreatureExport) {
    let mut map: HashMap<String, usize> =
        HashMap::with_capacity(creature.input + creature.neurons.len());
    for i in 0..creature.input {
        map.insert(format!("input-{i}"), i);
    }
    for (j, neuron) in creature.neurons.iter().enumerate() {
        map.insert(neuron.uuid.clone(), creature.input + j);
    }
    let resolve = |uuid: &str| -> usize { map.get(uuid).copied().unwrap_or(usize::MAX) };
    creature.synapses.sort_by_key(|s| {
        (
            resolve(&s.from_uuid),
            resolve(&s.to_uuid),
            parse_synapse_type(s.synapse_type.as_deref()) as u8,
        )
    });
}

fn after_sort(creature: &mut CreatureExport) {
    neat_core::sort_synapses_canonically(creature);
}

/// A shuffled creature of `n` synapses: forward-leaning edges, a mix of roles
/// (including `IF`-style condition/positive/negative) and a few unknown
/// endpoints that sort last.
fn fixture(n: usize) -> CreatureExport {
    let mut rng = SplitMix64(0x1030_C0DE_CAFE_F00D);
    let input = 100usize;
    let hidden = (n / 10).max(10);
    let output = 10usize;
    let mut neurons = Vec::with_capacity(hidden + output);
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
    for k in 0..output {
        neurons.push(NeuronExport {
            id: None,
            neuron_type: "output".to_string(),
            uuid: format!("o-{k}"),
            bias: 0.0,
            squash: Some("IDENTITY".to_string()),
            tags: None,
            frozen: None,
        });
    }
    let name = |idx: usize| -> String {
        if idx < input {
            format!("input-{idx}")
        } else if idx < input + hidden {
            format!("h-{}", idx - input)
        } else {
            format!("o-{}", idx - input - hidden)
        }
    };
    let mut synapses = Vec::with_capacity(n);
    for _ in 0..n {
        let from = rng.below(input + hidden);
        let to = input + rng.below(hidden + output);
        let (from_uuid, to_uuid) = match rng.below(1000) {
            0 => ("ghost-from".to_string(), name(to)),
            1 => (name(from), "ghost-to".to_string()),
            _ => (name(from), name(to)),
        };
        let synapse_type = match rng.below(10) {
            0 => Some("condition".to_string()),
            1 => Some("positive".to_string()),
            2 => Some("negative".to_string()),
            _ => None,
        };
        synapses.push(SynapseExport {
            from_uuid,
            to_uuid,
            weight: (rng.below(2000) as f64 - 1000.0) / 1000.0,
            synapse_type,
            frozen: None,
        });
    }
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
    reference_sort(&mut c);
    match order {
        "sorted" => {}
        "reversed" => c.synapses.reverse(),
        "nearly_sorted" => {
            let mut rng = SplitMix64(0x5EED_1030);
            let len = c.synapses.len();
            for _ in 0..(len / 100).max(1) {
                let i = rng.below(len - 1);
                c.synapses.swap(i, i + 1);
            }
        }
        other => panic!("unknown order {other}"),
    }
    c
}

/// Allocation count and peak bytes above the starting level for one sort.
fn measure(sort: fn(&mut CreatureExport), mut creature: CreatureExport) -> (usize, usize) {
    let base = CURRENT.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    PEAK.store(base, Relaxed);
    sort(&mut creature);
    let allocs = ALLOCS.load(Relaxed);
    let peak = PEAK.load(Relaxed).saturating_sub(base);
    black_box(&creature);
    (allocs, peak)
}

fn report_memory(_c: &mut Criterion) {
    eprintln!("| variant | order | n | allocations | peak bytes |");
    eprintln!("|---|---|---|---|---|");
    for n in SIZES {
        let shuffled = fixture(n);
        for order in ["shuffled", "sorted"] {
            for (variant, sort) in [
                ("before", reference_sort as fn(&mut CreatureExport)),
                ("after", after_sort as fn(&mut CreatureExport)),
            ] {
                let c = ordered(&shuffled, order);
                let (allocs, peak) = measure(sort, c);
                eprintln!("| {variant} | {order} | {n} | {allocs} | {peak} |");
            }
        }
    }
}

fn bench_canonical_sort(c: &mut Criterion) {
    let mut group = c.benchmark_group("canonical_sort");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(2));
    group.warm_up_time(Duration::from_millis(500));
    for n in SIZES {
        group.throughput(Throughput::Elements(n as u64));
        let shuffled = fixture(n);
        for order in ORDERS {
            let creature = ordered(&shuffled, order);
            for (variant, sort) in [
                ("before", reference_sort as fn(&mut CreatureExport)),
                ("after", after_sort as fn(&mut CreatureExport)),
            ] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{variant}/{order}"), n),
                    &creature,
                    |b, creature| {
                        b.iter_batched(
                            || creature.clone(),
                            |mut c| {
                                sort(&mut c);
                                c
                            },
                            BatchSize::LargeInput,
                        );
                    },
                );
            }
        }
        group.bench_with_input(BenchmarkId::new("keys_only", n), &shuffled, |b, c| {
            b.iter(|| {
                let mut map: HashMap<String, usize> =
                    HashMap::with_capacity(c.input + c.neurons.len());
                for i in 0..c.input {
                    map.insert(format!("input-{i}"), i);
                }
                for (j, neuron) in c.neurons.iter().enumerate() {
                    map.insert(neuron.uuid.clone(), c.input + j);
                }
                let resolve = |uuid: &str| map.get(uuid).copied().unwrap_or(usize::MAX);
                let keys: Vec<(usize, usize, u8)> = c
                    .synapses
                    .iter()
                    .map(|s| {
                        (
                            resolve(&s.from_uuid),
                            resolve(&s.to_uuid),
                            parse_synapse_type(s.synapse_type.as_deref()) as u8,
                        )
                    })
                    .collect();
                black_box(keys)
            });
        });
    }
    group.finish();
}

criterion_group!(benches, report_memory, bench_canonical_sort);
criterion_main!(benches);
