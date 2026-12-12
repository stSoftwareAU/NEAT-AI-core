//! Measures the fixed-point `compact_creature` (Issue #894) on the generated
//! scale creatures of `tests/common/compact_scale.rs`: passes, heap
//! allocation (bytes, calls, peak live), wall-clock runtime, neurons and
//! synapses before and after, and the output error of the compacted creature
//! against the original over 64 probe records (an MSE with the original's
//! outputs as targets, so a behaviour-preserving result scores ~0).
//!
//! Run: `cargo run --release -p neat-core --example compact_fixed_point_measure`.
//! Runtime is indicative only on a shared host.

#[allow(dead_code)]
#[path = "../tests/common/compact_scale.rs"]
mod compact_scale;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use compact_scale::{MEDIUM, PRODUCTION_SCALE, ScaleSpec, build, probes};
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CompactMode, CompactOptions, CreatureExport,
    compact_creature, compile_creature,
};

struct Counting;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        CALLS.fetch_add(1, Relaxed);
        let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(live, Relaxed);
        // SAFETY: same layout contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn outputs(creature: &CreatureExport, records: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut network = compile_creature(creature).expect("compiles");
    records
        .iter()
        .map(|r| network.activate(r, creature.output).to_vec())
        .collect()
}

fn mse(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut sum, mut n) = (0.0_f64, 0usize);
    for (x, y) in a.iter().zip(b) {
        for (p, q) in x.iter().zip(y) {
            sum += (f64::from(*p) - f64::from(*q)).powi(2);
            n += 1;
        }
    }
    sum / n as f64
}

fn measure(name: &str, spec: &ScaleSpec, label: &str, mode: CompactMode) {
    let scale = build(spec);
    let creature = scale.creature;
    let records = probes(spec.inputs, 64, spec.seed ^ 0x894);
    let original = outputs(&creature, &records);
    let options = CompactOptions {
        mode,
        feedback_loop: false,
    };
    let (bytes0, calls0) = (BYTES.load(Relaxed), CALLS.load(Relaxed));
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    let live0 = LIVE.load(Relaxed);
    let start = Instant::now();
    let report = compact_creature(&creature, &options).expect("compacts");
    let elapsed = start.elapsed();
    let bytes = BYTES.load(Relaxed) - bytes0;
    let calls = CALLS.load(Relaxed) - calls0;
    let peak = PEAK.load(Relaxed) - live0;
    let after = outputs(&report.creature, &records);
    println!(
        "| {name} | {label} | {} | {} / {} | {} / {} | {:.1} MiB | {calls} | {:.1} MiB | {:.0} ms | {:.3e} |",
        report.passes,
        creature.neurons.len(),
        report.creature.neurons.len(),
        creature.synapses.len(),
        report.creature.synapses.len(),
        bytes as f64 / 1_048_576.0,
        peak as f64 / 1_048_576.0,
        elapsed.as_secs_f64() * 1e3,
        mse(&original, &after),
    );
}

fn main() {
    println!(
        "| Class | Mode | Passes | Neurons before / after | Synapses before / after | Allocated | Alloc calls | Peak live | Runtime | Output MSE vs original |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for (name, spec) in [("Medium", &MEDIUM), ("Production", &PRODUCTION_SCALE)] {
        measure(name, spec, "Safe", CompactMode::Safe);
        measure(
            name,
            spec,
            "Aggressive",
            CompactMode::Aggressive {
                weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
                frozen_synapses: Vec::new(),
            },
        );
    }
}
