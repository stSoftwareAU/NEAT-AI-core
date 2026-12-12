//! Whole-creature compaction timing for `compact_creature` (Issue #779).
//!
//! One group, `compact_creature`, times the safe and aggressive modes over the
//! deterministic creature of `tests/common/compact_scale.rs` at two sizes: a
//! 1,000-hidden `medium` and the `production` size class (5,300 neurons
//! including inputs, ~87k synapses) that the NEAT-AI TypeScript pipeline was
//! measured on in `docs/research/compaction-synthetic-performance.md`. The
//! generator is shared with `tests/compact_creature_large.rs`, so the shape
//! timed here is the shape that suite proves correct.
//!
//! A second group, `score_verified`, times `score_verified_prune` on the same two
//! creatures with the deterministic scorer `-(synapses.len())`, which accepts
//! every tiny-edge removal in one batch (one candidate score plus the baseline).
//!
//! ```text
//! cargo bench -p neat-core --bench compact_creature
//! ```
//!
//! Opt-in only (`harness = false`), like every bench in this crate.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

#[allow(dead_code)] // shared generator; the bench needs only `build`
#[path = "../tests/common/compact_scale.rs"]
mod compact_scale;
use compact_scale::{MEDIUM, PRODUCTION_SCALE, build};

use neat_core::compact_tags::CompactionTags;
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CandidateScore, CompactMode, CompactOptions,
    ScoreVerifiedOptions, compact_creature, score_verified_prune,
};

fn bench_compact_creature(c: &mut Criterion) {
    let mut group = c.benchmark_group("compact_creature");
    group.sample_size(10);
    for (label, spec) in [("medium", MEDIUM), ("production", PRODUCTION_SCALE)] {
        let creature = build(&spec).creature;
        group.throughput(Throughput::Elements(
            (creature.neurons.len() + creature.synapses.len()) as u64,
        ));
        let modes = [
            ("safe", CompactMode::Safe),
            (
                "aggressive",
                CompactMode::Aggressive {
                    weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
                    frozen_synapses: vec![],
                },
            ),
        ];
        for (mode_label, mode) in modes {
            let options = CompactOptions {
                mode,
                feedback_loop: false,
            };
            group.bench_function(BenchmarkId::new(mode_label, label), |b| {
                b.iter(|| {
                    black_box(compact_creature(black_box(&creature), black_box(&options)).unwrap())
                });
            });
        }
    }
    group.finish();
}

fn bench_score_verified(c: &mut Criterion) {
    let mut group = c.benchmark_group("score_verified");
    group.sample_size(10);
    let options = ScoreVerifiedOptions {
        weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        frozen_synapses: vec![],
        feedback_loop: false,
        max_candidate_scores: 8,
    };
    for (label, spec) in [("medium", MEDIUM), ("production", PRODUCTION_SCALE)] {
        let creature = build(&spec).creature;
        group.throughput(Throughput::Elements(
            (creature.neurons.len() + creature.synapses.len()) as u64,
        ));
        group.bench_function(BenchmarkId::new("score_verified_prune", label), |b| {
            b.iter(|| {
                let mut tags = CompactionTags::default();
                black_box(
                    score_verified_prune::<std::convert::Infallible>(
                        black_box(&creature),
                        black_box(&options),
                        &mut tags,
                        |c| {
                            Ok(CandidateScore {
                                score: -(c.synapses.len() as f64),
                                out_of_sample: None,
                            })
                        },
                        || false,
                    )
                    .unwrap(),
                )
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_compact_creature, bench_score_verified);
criterion_main!(benches);
