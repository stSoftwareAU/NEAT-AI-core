//! Zero-edge batch boundary measurements (Issue #909).
//!
//! Measures, over the deterministic creature of `tests/common/compact_scale.rs`
//! at the `medium` and `production` size classes, what one `Safe`
//! `compact_creature` call does with planted exact-zero edges and what it costs:
//!
//! - neurons, synapses and passes before and after;
//! - exact-zero synapses before and after (the generator plants `spec.zero`);
//! - the candidate count avoided: synapses with
//!   `|w| < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD` before versus after the Safe
//!   call, i.e. the edges score-verified pruning would otherwise have to score;
//! - median wall time over several Safe calls, and allocation count and bytes
//!   per call (a counting global allocator wrapping `System`);
//! - batch boundary versus per-insertion: K zero-weight forward edges are
//!   inserted into the compacted creature, with one Safe compaction after all
//!   K versus one after each insertion. Both must end on the same creature.
//!
//! No GPU and no data scoring are involved. Invariants are `assert!`ed, so a
//! regression fails loudly.
//!
//! ```text
//! cargo run --release -p neat-core --example zero_edge_boundary
//! ```
//!
//! Timings are indicative only: they are taken on a shared, parallel host.
//! Counts, passes and allocations are the deterministic evidence.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[allow(dead_code)] // shared generator; the harness needs only a few items
#[path = "../tests/common/compact_scale.rs"]
mod compact_scale;
use compact_scale::{MEDIUM, PRODUCTION_SCALE, ScaleSpec, TINY_WEIGHT, build};

use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CompactMode, CompactOptions, CompactReport, CreatureExport,
    SynapseExport, compact_creature,
};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: delegates every call to `System`, only adding relaxed counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Clone, Copy, Default)]
struct Cost {
    time: Duration,
    allocs: u64,
    bytes: u64,
}

fn safe_options() -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop: false,
    }
}

fn compact_timed(creature: &CreatureExport) -> (CompactReport, Cost) {
    let options = safe_options();
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    let start = Instant::now();
    let report = compact_creature(creature, &options).expect("safe compaction succeeds");
    let time = start.elapsed();
    let allocs = ALLOCS.load(Ordering::Relaxed) - a0;
    let bytes = BYTES.load(Ordering::Relaxed) - b0;
    (
        report,
        Cost {
            time,
            allocs,
            bytes,
        },
    )
}

fn exact_zero(c: &CreatureExport) -> usize {
    c.synapses.iter().filter(|s| s.weight == 0.0).count()
}

fn below_threshold(c: &CreatureExport) -> usize {
    c.synapses
        .iter()
        .filter(|s| s.weight.abs() < AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD)
        .count()
}

/// `count` deterministic zero-weight forward edges between hidden neurons of
/// `c`, none duplicating an existing synapse nor each other.
fn zero_insertions(c: &CreatureExport, count: usize) -> Vec<SynapseExport> {
    let hidden: Vec<&str> = c
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.as_str())
        .collect();
    assert!(hidden.len() > 2, "need hidden neurons to insert between");
    let mut seen: HashSet<(&str, &str)> = c
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect();
    let mut out = Vec::new();
    let mut k = 0usize;
    while out.len() < count {
        let to = 1 + (k * 7_919) % (hidden.len() - 1);
        let from = (k * 31 + 7) % to;
        k += 1;
        if seen.insert((hidden[from], hidden[to])) {
            out.push(SynapseExport {
                from_uuid: hidden[from].to_string(),
                to_uuid: hidden[to].to_string(),
                weight: 0.0,
                synapse_type: None,
                frozen: None,
            });
        }
    }
    out
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000.0
}

fn measure(label: &str, spec: &ScaleSpec, runs: usize, k: usize) {
    let scale = build(spec);
    let before = scale.creature;
    let (report, first) = compact_timed(&before);
    let after = &report.creature;

    // Invariants derived from the generator's planted counts.
    assert_eq!(exact_zero(&before), spec.zero, "planted zero edges");
    assert_eq!(exact_zero(after), 0, "no exact-zero edge survives");
    assert_eq!(
        before.neurons.len() - after.neurons.len(),
        scale.dead_uuids.len(),
        "only the planted dead neurons go"
    );
    assert_eq!(
        after.synapses.len(),
        scale.live_synapses,
        "live synapses (tiny edges included) are kept"
    );
    let tiny_before = before
        .synapses
        .iter()
        .filter(|s| s.weight == TINY_WEIGHT)
        .count();
    assert_eq!(tiny_before, spec.tiny);

    let mut costs = vec![first];
    for _ in 1..runs {
        let (r, c) = compact_timed(&before);
        assert_eq!(&r.creature, after, "compaction is deterministic");
        costs.push(c);
    }
    let mut times: Vec<Duration> = costs.iter().map(|c| c.time).collect();
    times.sort();
    let median = times[times.len() / 2];

    let cand_before = below_threshold(&before);
    let cand_after = below_threshold(after);
    println!("== {label} (seed {}) ==", spec.seed);
    println!("| measure | before | after |");
    println!("|---|---:|---:|");
    println!(
        "| neurons | {} | {} |",
        before.neurons.len(),
        after.neurons.len()
    );
    println!(
        "| synapses | {} | {} |",
        before.synapses.len(),
        after.synapses.len()
    );
    println!("| exact-zero synapses | {} | {} |", exact_zero(&before), 0);
    println!(
        "| synapses with abs(w) < {AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD} | {cand_before} | {cand_after} |"
    );
    println!("| candidates avoided | {} | |", cand_before - cand_after);
    println!("| passes | | {} |", report.passes);
    println!(
        "| Safe call median ({runs} runs) | | {:.2} ms |",
        ms(median)
    );
    println!(
        "| allocations per call | | {} ({} bytes) |",
        costs[0].allocs, costs[0].bytes
    );
    assert!(
        costs.iter().all(|c| c.allocs == costs[0].allocs),
        "allocation count is stable per call"
    );
    assert_eq!(cand_before - cand_after, spec.zero);

    // Batch boundary versus per-insertion, starting from the compacted creature.
    let inserts = zero_insertions(after, k);

    let mut batched = after.clone();
    batched.synapses.extend(inserts.iter().cloned());
    let (batch_report, batch_cost) = compact_timed(&batched);
    assert_eq!(exact_zero(&batch_report.creature), 0);

    let mut running = after.clone();
    let mut each = Cost::default();
    for s in &inserts {
        running.synapses.push(s.clone());
        let (r, c) = compact_timed(&running);
        each.time += c.time;
        each.allocs += c.allocs;
        each.bytes += c.bytes;
        running = r.creature;
    }
    assert_eq!(exact_zero(&running), 0);
    assert_eq!(
        running, batch_report.creature,
        "both boundaries end on the same creature"
    );
    assert_eq!(&running, after, "inserted zero edges leave no trace");

    println!();
    println!("| {k} zero-edge insertions | compactions | total ms | allocations | bytes |");
    println!("|---|---:|---:|---:|---:|");
    println!(
        "| one compaction at the batch boundary | 1 | {:.2} | {} | {} |",
        ms(batch_cost.time),
        batch_cost.allocs,
        batch_cost.bytes
    );
    println!(
        "| one compaction per insertion | {k} | {:.2} | {} | {} |",
        ms(each.time),
        each.allocs,
        each.bytes
    );
    println!();
}

fn main() {
    measure("medium", &MEDIUM, 5, 100);
    measure("production", &PRODUCTION_SCALE, 5, 100);
}
