//! `compact_creature` on large creatures (Issue #779).
//!
//! The frozen TypeScript captures top out at 37 neurons, so they cannot show
//! that the native entry point keeps its contract at production size. These
//! tests run it on the generated creature of `common/compact_scale.rs`, whose
//! planted dead neurons, zero-weight edges and tiny edges make the expected
//! result derivable from the spec: the oracle is the count of what was
//! planted, and the forward pass of the **original** creature, never the
//! compaction under test.
//!
//! Wall-clock time is not asserted here (a shared CI host makes any bound
//! either flaky or vacuous). It is measured by the `compact_creature` bench
//! (`benches/compact_creature.rs`), which builds the same creature.

#[path = "common/compact_scale.rs"]
mod compact_scale;

use std::collections::HashSet;

use compact_scale::{MEDIUM, PRODUCTION_SCALE, ScaleSpec, TINY_WEIGHT, build, probes};
use neat_core::compact_tags::CompactionTags;
use neat_core::{
    AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CandidateScore, CompactMode, CompactOptions, CompactOutcome,
    CompactReport, CompactRule, CreatureExport, ScoreVerifiedOptions, compact_creature,
    compact_creature_json, compile_creature, score_verified_prune,
};

/// Safe compaction removes only dead neurons and zero-weight edges, which
/// contribute exactly nothing; the tolerance covers summation re-ordering.
const SAFE_TOL: f32 = 1e-5;

fn safe() -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Safe,
        feedback_loop: false,
    }
}

fn aggressive() -> CompactOptions {
    CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
            frozen_synapses: vec![],
        },
        feedback_loop: false,
    }
}

fn run(creature: &CreatureExport, options: &CompactOptions) -> CompactReport {
    compact_creature(creature, options).expect("a valid creature compacts")
}

fn outputs(creature: &CreatureExport, probes: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut network = compile_creature(creature).expect("compiles");
    probes
        .iter()
        .map(|probe| network.activate(probe, creature.output))
        .collect()
}

fn max_delta(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn rules(report: &CompactReport) -> Vec<CompactRule> {
    report.steps.iter().map(|step| step.rule).collect()
}

/// The safe pass on a large creature removes exactly what was planted for it
/// and keeps every output within tolerance of the original forward pass.
fn assert_safe_contract(spec: &ScaleSpec) {
    let scale = build(spec);
    let input = &scale.creature;
    // Guard against a vacuous pass: the planted structure is really there.
    assert_eq!(
        input.neurons.len(),
        scale.live_neurons + spec.dead,
        "fixture"
    );
    assert_eq!(
        input.synapses.len(),
        scale.live_synapses + spec.zero + 2 * spec.dead,
        "fixture"
    );

    let report = run(input, &safe());
    assert_eq!(report.outcome, CompactOutcome::Changed);
    // Issue #894: the fixed-point iteration must stabilise quickly — the
    // planted structure removes in a handful of passes, nowhere near the cap.
    assert!(
        report.passes <= 8,
        "safe compaction of a large creature must stabilise quickly, got {} passes",
        report.passes
    );

    assert_eq!(report.old_neurons, spec.hidden + spec.dead);
    assert_eq!(report.creature.neurons.len(), scale.live_neurons);
    assert_eq!(report.creature.synapses.len(), scale.live_synapses);
    let kept: HashSet<&str> = report
        .creature
        .neurons
        .iter()
        .map(|n| n.uuid.as_str())
        .collect();
    assert!(scale.dead_uuids.iter().all(|d| !kept.contains(d.as_str())));
    assert!(report.creature.synapses.iter().all(|s| s.weight != 0.0));
    assert_eq!(
        report
            .creature
            .synapses
            .iter()
            .filter(|s| s.weight == TINY_WEIGHT)
            .count(),
        spec.tiny,
        "safe keeps every tiny edge"
    );
    assert_eq!(
        rules(&report),
        vec![CompactRule::ZeroWeightPrune, CompactRule::Cleanup]
    );
    assert!(report.creature.forward_only, "forward_only is kept");

    let probes = probes(spec.inputs, 32, spec.seed ^ 0x5eed);
    let delta = max_delta(
        &outputs(input, &probes),
        &outputs(&report.creature, &probes),
    );
    assert!(delta <= SAFE_TOL, "safe moved an output by {delta}");

    // Idempotence at scale: a second safe pass has nothing left to do.
    let again = run(&report.creature, &safe());
    assert_eq!(again.outcome, CompactOutcome::NoOp);
    assert_eq!(again.creature, report.creature);
}

#[test]
fn safe_compaction_of_a_large_creature_removes_exactly_the_planted_dead_structure() {
    assert_safe_contract(&MEDIUM);
}

#[test]
fn safe_compaction_holds_at_the_production_size_class() {
    // 5,300 neurons including inputs, ~87k synapses: the size of the NEAT-AI
    // synthetic baseline the TypeScript pipeline took ~9 s on.
    let scale = build(&PRODUCTION_SCALE);
    assert_eq!(
        PRODUCTION_SCALE.inputs + scale.creature.neurons.len(),
        5_300,
        "8 inputs + 5,288 hidden (200 of them dead) + 4 outputs"
    );
    assert!(
        scale.creature.synapses.len() > 80_000,
        "fixture is production-sized"
    );
    assert_safe_contract(&PRODUCTION_SCALE);
}

#[test]
fn aggressive_compaction_of_a_large_creature_also_removes_every_tiny_edge() {
    let scale = build(&MEDIUM);
    let report = run(&scale.creature, &aggressive());

    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.creature.neurons.len(), scale.live_neurons);
    assert_eq!(
        report.creature.synapses.len(),
        scale.live_synapses - MEDIUM.tiny
    );
    assert!(
        report
            .creature
            .synapses
            .iter()
            .all(|s| s.weight != TINY_WEIGHT)
    );
    assert!(rules(&report).contains(&CompactRule::AggressivePrune));

    // Each pruned edge carried |w| = 1e-6 times a source in [-1, 1] into a
    // TANH (slope <= 1): 400 of them inject at most 4e-4 of pre-activation
    // change in total. Downstream weights (|w| <= 0.5) can carry it onward, so
    // the bound is a loose 1e-3 rather than a propagated derivation; the
    // non-zero floor guards against a vacuous pass where nothing was pruned.
    let probes = probes(MEDIUM.inputs, 32, 7);
    let delta = max_delta(
        &outputs(&scale.creature, &probes),
        &outputs(&report.creature, &probes),
    );
    assert!(delta > 0.0, "the pruned edges carried signal");
    assert!(delta <= 1e-3, "aggressive moved an output by {delta}");
}

#[test]
fn a_large_creature_compacts_identically_on_repeated_calls() {
    // No hidden state survives a call, so an abandoned attempt (a caller's
    // deadline firing) leaves nothing behind for the retry to see.
    let scale = build(&MEDIUM);
    for options in [safe(), aggressive()] {
        let first = run(&scale.creature, &options);
        let second = run(&scale.creature, &options);
        assert_eq!(first.creature, second.creature);
        assert_eq!(first.steps, second.steps);
    }
}

#[test]
fn the_json_abi_answers_the_native_result_for_a_large_creature() {
    let scale = build(&MEDIUM);
    let request = serde_json::json!({ "creature": scale.creature, "mode": "safe" }).to_string();
    let answer: serde_json::Value = serde_json::from_str(&compact_creature_json(&request)).unwrap();
    assert_eq!(answer["ok"], true, "{}", answer["failure"]);
    let wire: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_eq!(wire, run(&scale.creature, &safe()).creature);
}

#[test]
fn score_verified_prune_of_a_large_creature_accepts_every_tiny_edge_in_one_score() {
    // `-(synapses)` rewards any removal, so the root batch of every nominated
    // tiny edge is accepted at once. The trial's safe compaction also drops the
    // planted zero edges and dead neurons, so the final count is the live
    // synapses less the tiny ones, as in the aggressive test above.
    let scale = build(&MEDIUM);
    let options = ScoreVerifiedOptions {
        weight_threshold: AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD,
        frozen_synapses: vec![],
        feedback_loop: false,
        max_candidate_scores: 8,
    };
    let mut tags = CompactionTags::default();
    let report = score_verified_prune::<std::convert::Infallible>(
        &scale.creature,
        &options,
        &mut tags,
        |c| {
            Ok(CandidateScore {
                score: -(c.synapses.len() as f64),
                out_of_sample: None,
            })
        },
        || false,
    )
    .expect("a valid creature scores");

    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.candidates, MEDIUM.tiny);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(report.accepted.len(), MEDIUM.tiny);
    assert_eq!(
        report.creature.synapses.len(),
        scale.live_synapses - MEDIUM.tiny
    );
    assert!(
        report
            .creature
            .synapses
            .iter()
            .all(|s| s.weight != TINY_WEIGHT)
    );
}
