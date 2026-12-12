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
//! The `*_one_harmful` cases plant a scorer that punishes the absence of one tiny
//! edge, forcing the bisection down to that single edge (at most
//! `2 * ceil(log2 n) + 1` trial scores for `n` candidates).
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
use compact_scale::{MEDIUM, PRODUCTION_SCALE, TINY_WEIGHT, build};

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

fn bench_score_verified_one_harmful(c: &mut Criterion) {
    let mut group = c.benchmark_group("score_verified");
    group.sample_size(10);
    let options = ScoreVerifiedOptions {
        weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        frozen_synapses: vec![],
        feedback_loop: false,
    };
    for (label, spec) in [("medium", MEDIUM), ("production", PRODUCTION_SCALE)] {
        let creature = build(&spec).creature;
        // One untyped tiny edge is the only one whose removal the scorer punishes.
        let harmful = creature
            .synapses
            .iter()
            .find(|s| s.weight == TINY_WEIGHT && s.synapse_type.is_none())
            .map(|s| (s.from_uuid.clone(), s.to_uuid.clone()))
            .expect("fixture plants untyped tiny edges");
        let run = || {
            let mut tags = CompactionTags::default();
            score_verified_prune::<std::convert::Infallible>(
                &creature,
                &options,
                &mut tags,
                |c| {
                    let present = c
                        .synapses
                        .iter()
                        .any(|s| s.from_uuid == harmful.0 && s.to_uuid == harmful.1);
                    let penalty = if present { 0.0 } else { 1e6 };
                    Ok(CandidateScore {
                        score: -(c.synapses.len() as f64) - penalty,
                        out_of_sample: None,
                    })
                },
                || false,
            )
            .unwrap()
        };
        // Sanity check outside the timed closure: the bench must time bisection.
        let report = run();
        assert_eq!(report.outcome, neat_core::CompactOutcome::Changed);
        assert!(
            report
                .creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == harmful.0 && s.to_uuid == harmful.1),
            "the harmful edge must survive"
        );
        let bound = 2 * (report.candidates as f64).log2().ceil() as usize + 1;
        assert!(
            report.candidate_scores <= bound && report.candidate_scores > 1,
            "candidate_scores {} outside (1, {bound}]",
            report.candidate_scores
        );
        eprintln!(
            "{label}_one_harmful: candidates={} candidate_scores={}",
            report.candidates, report.candidate_scores
        );
        group.throughput(Throughput::Elements(
            (creature.neurons.len() + creature.synapses.len()) as u64,
        ));
        group.bench_function(
            BenchmarkId::new("score_verified_prune_one_harmful", label),
            |b| b.iter(|| black_box(run())),
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_compact_creature,
    bench_score_verified,
    bench_score_verified_one_harmful
);
criterion_main!(benches);
