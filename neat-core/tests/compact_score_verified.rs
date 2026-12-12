//! Score-verified speculative pruning (Issue #895).
//!
//! Every assertion is on an observable outcome: the returned creature, the
//! derived score counts, the typed error, or the numbers the crate's real
//! forward pass produces. Scorers are deterministic and nothing is timed.

use neat_core::compact_tags::CompactionTags;
use neat_core::{
    AggressivePruneError, CandidateScore, CompactError, CompactMode, CompactOptions,
    CompactOutcome, CreatureExport, NeuronExport, ScoreVerifiedError, ScoreVerifiedOptions,
    SynapseExport, SynapseKey, SynapseType, aggressive_prune, compact_creature, compile_creature,
    score_verified_prune,
};

const OUT: &str = "output-0";

fn neuron(kind: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
    }
}

fn syn(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
    }
}

fn key(from: &str, to: &str, role: SynapseType) -> SynapseKey {
    SynapseKey {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        role,
    }
}

fn plain_key(from: &str) -> SynapseKey {
    key(from, OUT, SynapseType::Standard)
}

fn creature(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

/// `input-0 -> output` at 1.0 plus `n` tiny edges `input-k -> output` of
/// weight `k * 1e-6`, negative for even `k` (so every magnitude is distinct
/// and both signs occur). `n <= 256` keeps every tiny weight under `1e-3`.
fn plain(n: usize) -> CreatureExport {
    let mut synapses = vec![syn("input-0", OUT, 1.0, None)];
    for k in 1..=n {
        let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
        synapses.push(syn(
            &format!("input-{k}"),
            OUT,
            sign * k as f64 * 1e-6,
            None,
        ));
    }
    creature(
        n + 1,
        vec![neuron("output", OUT, 0.0, "IDENTITY")],
        synapses,
    )
}

fn options(max_candidate_scores: usize) -> ScoreVerifiedOptions {
    ScoreVerifiedOptions {
        weight_threshold: 1e-3,
        frozen_synapses: vec![],
        feedback_loop: false,
        max_candidate_scores,
    }
}

fn fewer_synapses(c: &CreatureExport) -> Result<CandidateScore, String> {
    Ok(CandidateScore {
        score: -(c.synapses.len() as f64),
        out_of_sample: None,
    })
}

fn has_edge(c: &CreatureExport, from: &str) -> bool {
    c.synapses.iter().any(|s| s.from_uuid == from)
}

fn run(
    c: &CreatureExport,
    o: &ScoreVerifiedOptions,
    scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, String>,
) -> neat_core::ScoreVerifiedReport {
    let mut tags = CompactionTags::default();
    score_verified_prune(c, o, &mut tags, scorer, || false).expect("score-verified prune")
}

#[test]
fn an_improving_batch_is_accepted_in_a_single_score() {
    // 4 tiny edges + 1 big edge: baseline -5; all tiny removed -> -1 at once.
    let input = plain(4);
    let report = run(&input, &options(10), fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.candidates, 4);
    assert_eq!(report.candidate_scores, 1);
    assert!(!report.budget_exhausted);
    assert_eq!(report.baseline.score, -5.0);
    assert_eq!(report.best.score, -1.0);
    // Order is |weight| ascending: 1e-6, 2e-6, 3e-6, 4e-6.
    assert_eq!(
        report.accepted,
        vec![
            plain_key("input-1"),
            plain_key("input-2"),
            plain_key("input-3"),
            plain_key("input-4")
        ]
    );
    assert_eq!(
        report.creature.synapses,
        vec![syn("input-0", OUT, 1.0, None)]
    );
}

#[test]
fn an_equal_score_is_rejected_and_costs_the_full_bisection_tree() {
    // A constant scorer never beats the baseline strictly. Every node of the
    // binary split tree over n = 6 candidates is scored once: 2n - 1 = 11.
    let input = plain(6);
    let mut tags = CompactionTags::default();
    let before = tags.clone();
    let report = score_verified_prune(
        &input,
        &options(100),
        &mut tags,
        |_| {
            Ok::<_, String>(CandidateScore {
                score: 1.0,
                out_of_sample: None,
            })
        },
        || false,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, input);
    assert!(report.accepted.is_empty());
    assert_eq!(report.candidates, 6);
    assert_eq!(report.candidate_scores, 11);
    assert!(!report.budget_exhausted);
    assert_eq!(tags, before);
}

fn harmful_scorer(
    harmful: &'static str,
) -> impl FnMut(&CreatureExport) -> Result<CandidateScore, String> {
    move |c| {
        let penalty = if has_edge(c, harmful) { 0.0 } else { 1000.0 };
        Ok(CandidateScore {
            score: -(c.synapses.len() as f64) - penalty,
            out_of_sample: None,
        })
    }
}

#[test]
fn one_harmful_edge_among_eight_is_kept_and_the_rest_removed() {
    // Root batch rejected (1); then at group sizes 4, 2 and 1 one half is
    // accepted and the half holding the harmful edge is rejected (2 each):
    // 1 + 2 * log2(8) = 7.
    let input = plain(8);
    let report = run(&input, &options(100), harmful_scorer("input-5"));
    assert_eq!(report.candidates, 8);
    assert_eq!(report.candidate_scores, 7);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted.len(), 7);
    assert!(!report.accepted.contains(&plain_key("input-5")));
    assert_eq!(
        report.creature.synapses,
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-5", OUT, 5.0 * 1e-6, None)
        ]
    );
    // Baseline -9; best keeps two edges and no penalty: -2.
    assert_eq!(report.baseline.score, -9.0);
    assert_eq!(report.best.score, -2.0);
}

#[test]
fn a_256_candidate_creature_costs_far_fewer_scores_than_edges() {
    // 1 + 2 * log2(256) = 17 scores, against 256 for one score per edge.
    let input = plain(256);
    let report = run(&input, &options(1000), harmful_scorer("input-100"));
    assert_eq!(report.candidates, 256);
    assert_eq!(report.candidate_scores, 17);
    assert_eq!(report.accepted.len(), 255);
    assert_eq!(report.creature.synapses.len(), 2);
    assert!(has_edge(&report.creature, "input-100"));
}

#[test]
fn the_budget_stops_the_search_and_reports_it() {
    // One score is spent on the rejected root batch; the next trial is refused.
    let input = plain(4);
    let report = run(&input, &options(1), |_| {
        Ok(CandidateScore {
            score: 0.0,
            out_of_sample: None,
        })
    });
    assert!(report.budget_exhausted);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, input);

    // A budget that exactly covers an accepted root batch is not exhausted.
    let report = run(&plain(4), &options(1), fewer_synapses);
    assert!(!report.budget_exhausted);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(report.outcome, CompactOutcome::Changed);
}

#[test]
fn a_worse_out_of_sample_score_rejects_an_in_sample_improvement() {
    // n = 2: nodes of the split tree = 2n - 1 = 3, all rejected.
    let input = plain(2);
    let full = input.synapses.len();
    let report = run(&input, &options(100), |c| {
        Ok(CandidateScore {
            score: -(c.synapses.len() as f64),
            out_of_sample: Some(if c.synapses.len() < full { -1.0 } else { 0.0 }),
        })
    });
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.candidate_scores, 3);
    assert_eq!(report.creature, input);

    // An equal out-of-sample score does not block the improvement.
    let report = run(&plain(2), &options(100), |c| {
        Ok(CandidateScore {
            score: -(c.synapses.len() as f64),
            out_of_sample: Some(0.5),
        })
    });
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.candidate_scores, 1);
}

#[test]
fn an_out_of_sample_score_present_on_one_side_only_is_refused() {
    let input = plain(2);
    let mut tags = CompactionTags::default();
    let mut calls = 0;
    let result = score_verified_prune(
        &input,
        &options(100),
        &mut tags,
        |c| {
            calls += 1;
            Ok::<_, String>(CandidateScore {
                score: -(c.synapses.len() as f64),
                out_of_sample: if calls == 1 { Some(0.0) } else { None },
            })
        },
        || false,
    );
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::OutOfSampleMismatch)
    ));
}

/// Hidden `IF` fixture. Inputs `i0, i1, i2` are `input-0..2`.
///
/// - condition: `i1 -> IF` 1.0 and `i2 -> IF` 1e-4 (tiny)
/// - positive:  `i0 -> IF` 1.0 and `i2 -> IF` 1e-6 (tiny)
/// - negative:  `i0 -> IF` -1.0
/// - `IF -> output` 1.0
fn if_creature() -> CreatureExport {
    creature(
        3,
        vec![
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        vec![
            syn("input-1", "if-0", 1.0, Some("condition")),
            syn("input-2", "if-0", 1e-4, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-2", "if-0", 1e-6, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
        ],
    )
}

fn forward(c: &CreatureExport, record: &[f32]) -> f32 {
    compile_creature(c).unwrap().activate(record, 1)[0]
}

#[test]
fn a_tiny_condition_edge_that_flips_the_if_branch_is_kept() {
    let input = if_creature();
    // Records (i0, i1, i2). With i1 = 0 the condition sum is 1e-4 * i2.
    // r1: i2 = +1 -> condition 1e-4 > 0 -> positive branch: 2 + 1e-6 ~ 2.0.
    //     Without the tiny condition edge the sum is 0 (not > 0) -> negative
    //     branch: -2.
    // r2: i2 = -1 -> condition -1e-4 -> negative branch: -3 (same either way).
    let records: [[f32; 3]; 2] = [[2.0, 0.0, 1.0], [3.0, 0.0, -1.0]];
    let targets: Vec<f32> = records.iter().map(|r| forward(&input, r)).collect();
    assert!((targets[0] - 2.0).abs() < 1e-5);
    assert!((targets[1] + 3.0).abs() < 1e-5);

    let mse_scorer = |c: &CreatureExport| -> Result<CandidateScore, String> {
        let mut net = compile_creature(c).map_err(|e| format!("{e:?}"))?;
        let mse: f64 = records
            .iter()
            .zip(&targets)
            .map(|(r, t)| {
                let d = f64::from(net.activate(r, 1)[0]) - f64::from(*t);
                d * d
            })
            .sum::<f64>()
            / records.len() as f64;
        Ok(CandidateScore {
            score: -mse - 1e-9 * c.synapses.len() as f64,
            out_of_sample: None,
        })
    };
    let report = run(&input, &options(100), mse_scorer);
    // Candidates, |w| ascending: positive 1e-6 sibling, then condition 1e-4.
    // Both together flip r1 (squared error 16, mean 8): rejected. Splitting:
    // the positive sibling moves r1 by 1e-6 (mean squared error ~5e-13, below
    // the 1e-9 reward for one fewer synapse): accepted. The condition edge
    // alone: rejected. Scores: root + 2 halves = 3.
    assert_eq!(report.candidates, 2);
    assert_eq!(report.candidate_scores, 3);
    assert_eq!(
        report.accepted,
        vec![key("input-2", "if-0", SynapseType::Positive)]
    );
    assert!(
        report
            .creature
            .synapses
            .contains(&syn("input-2", "if-0", 1e-4, Some("condition")))
    );
    assert!(
        !report
            .creature
            .synapses
            .contains(&syn("input-2", "if-0", 1e-6, Some("positive")))
    );
    assert_eq!(report.creature.synapses.len(), 5);
}

#[test]
fn frozen_edges_and_the_last_edge_of_an_if_role_are_never_removed() {
    // Condition: a single tiny edge (the last of its role). Positive: a big
    // edge and a tiny frozen sibling. Plus one removable tiny output edge.
    let input = creature(
        4,
        vec![
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        vec![
            syn("input-1", "if-0", 1e-5, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-2", "if-0", 1e-6, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
            syn("input-3", OUT, 2e-6, None),
        ],
    );
    let mut o = options(100);
    o.frozen_synapses = vec![key("input-2", "if-0", SynapseType::Positive)];
    let mut seen: Vec<CreatureExport> = Vec::new();
    let report = run(&input, &o, |c| {
        seen.push(c.clone());
        fewer_synapses(c)
    });
    assert_eq!(report.candidates, 1);
    assert_eq!(report.accepted, vec![plain_key("input-3")]);
    assert_eq!(report.creature.synapses.len(), 5);
    assert_eq!(seen.len(), 2); // baseline + one trial
    for c in &seen {
        assert!(
            c.synapses
                .contains(&syn("input-1", "if-0", 1e-5, Some("condition")))
        );
        assert!(
            c.synapses
                .contains(&syn("input-2", "if-0", 1e-6, Some("positive")))
        );
    }
}

#[test]
fn several_tiny_edges_of_one_if_role_never_all_go() {
    let input = creature(
        3,
        vec![
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        vec![
            syn("input-1", "if-0", 1e-5, Some("condition")),
            syn("input-2", "if-0", 2e-5, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-0", "if-0", -1.0, Some("negative")),
            syn("if-0", OUT, 1.0, None),
        ],
    );
    let mut seen: Vec<CreatureExport> = Vec::new();
    let report = run(&input, &options(100), |c| {
        seen.push(c.clone());
        fewer_synapses(c)
    });
    let conditions = |c: &CreatureExport| {
        c.synapses
            .iter()
            .filter(|s| s.synapse_type.as_deref() == Some("condition"))
            .count()
    };
    // Two condition edges, one must survive: one is removed.
    assert_eq!(conditions(&report.creature), 1);
    assert_eq!(report.accepted.len(), 1);
    assert!(seen.iter().all(|c| conditions(c) >= 1));
}

#[test]
fn an_exact_zero_weight_edge_is_not_a_candidate() {
    let input = creature(
        4,
        vec![neuron("output", OUT, 0.0, "IDENTITY")],
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-1", OUT, 0.0, None),
            syn("input-2", OUT, 1e-6, None),
            syn("input-3", OUT, -0.0, None),
        ],
    );
    let report = run(&input, &options(100), fewer_synapses);
    // Only input-2 is nominated: +0.0 and -0.0 belong to the exact pass.
    assert_eq!(report.candidates, 1);
    assert_eq!(report.accepted, vec![plain_key("input-2")]);
}

#[test]
fn a_prune_that_strands_a_biased_hidden_neuron_keeps_the_declared_width() {
    // `h` (bias 0.5, identity) is fed only by a tiny edge; pruning it strands
    // `h`, which the canonical cleanup keeps alive as a constant carrying its
    // live bias. Output at input 1.0 is 1.0 + 0.5 either way (+1e-6 before).
    let input = creature(
        1,
        vec![
            neuron("hidden", "h", 0.5, "IDENTITY"),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        vec![
            syn("input-0", "h", 1e-6, None),
            syn("h", OUT, 1.0, None),
            syn("input-0", OUT, 1.0, None),
        ],
    );
    let report = run(&input, &options(100), fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(
        report.accepted,
        vec![key("input-0", "h", SynapseType::Standard)]
    );
    assert_eq!(report.creature.input, input.input);
    assert_eq!(report.creature.output, input.output);
    assert!((forward(&report.creature, &[1.0]) - 1.5).abs() < 1e-5);

    // The scored creature is already compacted: another Safe pass is a no-op.
    let again = compact_creature(
        &report.creature,
        &CompactOptions {
            mode: CompactMode::Safe,
            feedback_loop: false,
        },
    )
    .unwrap();
    assert_eq!(again.outcome, CompactOutcome::NoOp);
}

#[test]
fn an_expired_deadline_refuses_and_leaves_the_tags_alone() {
    let input = plain(3);
    let mut tags = CompactionTags::default();
    let before = tags.clone();
    let result = score_verified_prune(&input, &options(10), &mut tags, fewer_synapses, || true);
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::Compact(
            CompactError::DeadlineExceeded { .. }
        ))
    ));
    assert_eq!(tags, before);
}

#[test]
fn a_nan_threshold_is_refused() {
    let mut o = options(10);
    o.weight_threshold = f64::NAN;
    let mut tags = CompactionTags::default();
    let result = score_verified_prune(&plain(2), &o, &mut tags, fewer_synapses, || false);
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::Compact(CompactError::Aggressive(
            AggressivePruneError::NanThreshold
        )))
    ));
}

#[test]
fn a_nan_score_is_refused_for_the_baseline_and_for_a_trial() {
    let nan = |_: &CreatureExport| -> Result<CandidateScore, String> {
        Ok(CandidateScore {
            score: f64::NAN,
            out_of_sample: None,
        })
    };
    let mut tags = CompactionTags::default();
    let result = score_verified_prune(&plain(2), &options(10), &mut tags, nan, || false);
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::NonFiniteScore { .. })
    ));

    let mut calls = 0;
    let result = score_verified_prune(
        &plain(2),
        &options(10),
        &mut tags,
        |_| {
            calls += 1;
            Ok::<_, String>(CandidateScore {
                score: if calls == 1 { 0.0 } else { f64::NAN },
                out_of_sample: None,
            })
        },
        || false,
    );
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::NonFiniteScore { .. })
    ));
}

#[test]
fn a_scorer_failure_is_passed_through_and_the_tags_stay_put() {
    let mut tags = CompactionTags::default();
    let before = tags.clone();
    let result = score_verified_prune(
        &plain(2),
        &options(10),
        &mut tags,
        |_| Err::<CandidateScore, _>("boom".to_string()),
        || false,
    );
    assert!(matches!(result, Err(ScoreVerifiedError::Scorer(ref e)) if e == "boom"));
    assert_eq!(tags, before);
}

#[test]
fn the_nominated_candidates_match_the_structural_owner() {
    // The driver adds no pruning rule of its own: on a plain creature its
    // candidate count is what `aggressive_prune` removes.
    let input = plain(8);
    let owner = aggressive_prune(&input, 1e-3, &[])
        .unwrap()
        .removed_synapses;
    let report = run(&input, &options(100), fewer_synapses);
    assert_eq!(report.candidates, owner);
}
