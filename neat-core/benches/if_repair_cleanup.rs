//! Cleanup's `IF` repair on a fleet-sized `IF`-heavy creature (NEAT-AI#4281,
//! #4283).
//!
//! One group, `if_repair_cleanup`, times public entry points over the
//! deterministic creature of `tests/common/if_heavy_scale.rs` (13,010 listed
//! neurons, 9,000 of them `IF`, 64,000 synapses):
//!
//! - `cleanup/{downgrade,rewrite}/fixed_point` — `cleanup_creature_with` on a
//!   creature that is already a cleanup fixed point, so the pass changes
//!   nothing: the cost NEAT-AI pays on every `fix()` and every no-op
//!   `finaliseExactZero`.
//! - `cleanup/{downgrade,rewrite}/broken` — the same shape with every tenth
//!   `IF` built without its negative arm (900 repairs).
//! - `cleanup/rewrite/decided` — the same shape with every third `IF`'s
//!   condition read from a constant (3,000 flattens in one pass).
//! - `finalise_exact_zero/fixed_point` — the whole `exactZero` compact mode on
//!   the fixed point, answering `noOp`.
//!
//! The bench uses public API only, so it runs unchanged on the commit before
//! the change for a before/after comparison:
//!
//! ```text
//! cargo bench -p neat-core --bench if_repair_cleanup
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

#[allow(dead_code)] // shared generator; the bench needs only `build`
#[path = "../tests/common/if_heavy_scale.rs"]
mod if_heavy_scale;
use if_heavy_scale::{FLEET_SCALE, FLEET_SCALE_BROKEN, FLEET_SCALE_DECIDED, build};

use neat_core::compact_tags::CompactionTags;
use neat_core::{CleanupOptions, IfRepair, cleanup_creature_with, finalise_exact_zero};

fn options(if_repair: IfRepair) -> CleanupOptions {
    CleanupOptions {
        if_repair,
        ..CleanupOptions::default()
    }
}

fn bench_if_repair_cleanup(c: &mut Criterion) {
    let mut group = c.benchmark_group("if_repair_cleanup");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(5));

    for (mode_label, if_repair) in [
        ("downgrade", IfRepair::Downgrade),
        ("rewrite", IfRepair::Rewrite),
    ] {
        // Settle the generated creature to its cleanup fixed point first, so
        // the timed call is the no-op every `fix()` pays.
        let fixed_point = cleanup_creature_with(&build(&FLEET_SCALE), options(if_repair))
            .expect("the generated creature cleans")
            .creature;
        let settled = cleanup_creature_with(&fixed_point, options(if_repair))
            .expect("the fixed point cleans");
        assert!(!settled.changed, "a fixed point is a no-op");

        let broken = build(&FLEET_SCALE_BROKEN);
        for (shape_label, creature) in [("fixed_point", fixed_point), ("broken", broken)] {
            group.throughput(Throughput::Elements(
                (creature.neurons.len() + creature.synapses.len()) as u64,
            ));
            group.bench_function(
                BenchmarkId::new(format!("cleanup/{mode_label}"), shape_label),
                |b| {
                    b.iter(|| {
                        black_box(
                            cleanup_creature_with(black_box(&creature), options(if_repair))
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }

    let decided = build(&FLEET_SCALE_DECIDED);
    group.throughput(Throughput::Elements(
        (decided.neurons.len() + decided.synapses.len()) as u64,
    ));
    group.bench_function(BenchmarkId::new("cleanup/rewrite", "decided"), |b| {
        b.iter(|| {
            black_box(
                cleanup_creature_with(black_box(&decided), options(IfRepair::Rewrite)).unwrap(),
            )
        });
    });

    let fixed_point = cleanup_creature_with(&build(&FLEET_SCALE), CleanupOptions::default())
        .expect("the generated creature cleans")
        .creature;
    group.bench_function(
        BenchmarkId::new("finalise_exact_zero", "fixed_point"),
        |b| {
            b.iter(|| {
                let mut tags = CompactionTags::default();
                let outcome = finalise_exact_zero(black_box(&fixed_point), &[], &mut tags).unwrap();
                assert!(!outcome.changed, "a fixed point finalises as noOp");
                black_box(outcome)
            });
        },
    );
    group.finish();
}

criterion_group!(benches, bench_if_repair_cleanup);
criterion_main!(benches);
