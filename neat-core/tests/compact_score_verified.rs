//! Score-verified speculative pruning (Issue #895).
//!
//! Every assertion is on an observable outcome: the returned creature, the
//! derived score counts, the typed error, or the numbers the crate's real
//! forward pass produces. Scorers are deterministic and nothing is timed.

use std::cell::Cell;

use neat_core::compact_tags::{CompactTag, CompactionTags};
use neat_core::{
    AggressivePruneError, CandidateScore, CompactError, CompactMode, CompactOptions,
    CompactOutcome, CreatureExport, MemeticExport, NeuronExport, ScoreVerifiedError,
    ScoreVerifiedOptions, SynapseContribution, SynapseExport, SynapseKey, SynapseType,
    compact_creature, compile_creature, score_verified_prune, score_verified_prune_ranked,
};

const OUT: &str = "output-0";

fn neuron(kind: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        frozen: None,
    }
}

fn syn(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: role.map(str::to_string),
        frozen: None,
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

fn options() -> ScoreVerifiedOptions {
    ScoreVerifiedOptions {
        weight_threshold: 1e-3,
        frozen_synapses: vec![],
        feedback_loop: false,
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
    let report = run(&input, &options(), fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.candidates, 4);
    assert_eq!(report.candidate_scores, 1);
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
    // Non-empty, and holding the tag of `input-1`, which a pruned creature
    // would drop: a wrongful write-back would be visible.
    let mut tags = tagged();
    let before = tags.clone();
    assert!(!before.synapses.is_empty());
    let report = score_verified_prune(
        &input,
        &options(),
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
    assert_eq!(tags, before);
}

/// One live edge, one exact `0.0` edge (the Safe rewrite removes it) and one
/// tiny live edge `input-2 -> output` that is the only prune candidate.
fn zero_and_tiny() -> CreatureExport {
    creature(
        3,
        vec![neuron("output", OUT, 0.0, "IDENTITY")],
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-1", OUT, 0.0, None),
            syn("input-2", OUT, 1e-6, None),
        ],
    )
}

/// Prefers fewer synapses and charges `penalty` when the tiny edge is gone.
fn tiny_edge_costs(penalty: f64) -> impl FnMut(&CreatureExport) -> Result<CandidateScore, String> {
    move |c| {
        let loss = if has_edge(c, "input-2") { 0.0 } else { penalty };
        Ok(CandidateScore {
            score: -(c.synapses.len() as f64) - loss,
            out_of_sample: None,
        })
    }
}

#[test]
fn a_gain_from_the_safe_rewrite_is_not_credited_to_a_harmful_batch() {
    // n = 3 synapses in the input. The Safe rewrite alone drops the exact-zero
    // edge, so the like-for-like baseline has n - 1 = 2 edges: -2.
    //
    // Penalty 1.5: the pruned trial has 1 edge and loses the tiny edge:
    // -1 - 1.5 = -2.5. Against a raw-input baseline of -n = -3 that would be
    // wrongly accepted (-2.5 > -3), but the Safe rewrite's own gain is not the
    // batch's, and -2.5 < -2: rejected.
    let input = zero_and_tiny();
    let n = input.synapses.len();
    let report = run(&input, &options(), tiny_edge_costs(1.5));
    assert_eq!(report.candidates, 1);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert!(report.accepted.is_empty());
    assert!(has_edge(&report.creature, "input-2"));
    assert_eq!(report.creature, input);
    assert_eq!(report.baseline.score, -((n - 1) as f64));
    assert_eq!(report.best, report.baseline);

    // Positive control: penalty 0.5 gives -1 - 0.5 = -1.5 > -2, accepted.
    let report = run(&input, &options(), tiny_edge_costs(0.5));
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted, vec![plain_key("input-2")]);
    assert!(!has_edge(&report.creature, "input-2"));
    assert_eq!(report.baseline.score, -2.0);
    assert_eq!(report.best.score, -1.5);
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
    let report = run(&input, &options(), harmful_scorer("input-5"));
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
    let report = run(&input, &options(), harmful_scorer("input-100"));
    assert_eq!(report.candidates, 256);
    assert_eq!(report.candidate_scores, 17);
    assert_eq!(report.accepted.len(), 255);
    assert_eq!(report.creature.synapses.len(), 2);
    assert!(has_edge(&report.creature, "input-100"));
}

#[test]
fn a_worse_out_of_sample_score_rejects_an_in_sample_improvement() {
    // n = 2: nodes of the split tree = 2n - 1 = 3, all rejected.
    let input = plain(2);
    let full = input.synapses.len();
    let report = run(&input, &options(), |c| {
        Ok(CandidateScore {
            score: -(c.synapses.len() as f64),
            out_of_sample: Some(if c.synapses.len() < full { -1.0 } else { 0.0 }),
        })
    });
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.candidate_scores, 3);
    assert_eq!(report.creature, input);

    // An equal out-of-sample score does not block the improvement.
    let report = run(&plain(2), &options(), |c| {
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
        &options(),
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
    let report = run(&input, &options(), mse_scorer);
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
    let mut o = options();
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
    let report = run(&input, &options(), |c| {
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
    let report = run(&input, &options(), fewer_synapses);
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
    let report = run(&input, &options(), fewer_synapses);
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
    // Non-empty, and holding the tag of `input-1`, which a pruned creature
    // would drop: a wrongful write-back would be visible.
    let mut tags = tagged();
    let before = tags.clone();
    assert!(!before.synapses.is_empty());
    let result = score_verified_prune(&input, &options(), &mut tags, fewer_synapses, || true);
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
    let mut o = options();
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
    let result = score_verified_prune(&plain(2), &options(), &mut tags, nan, || false);
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::NonFiniteScore { .. })
    ));

    let mut calls = 0;
    let result = score_verified_prune(
        &plain(2),
        &options(),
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
    // Non-empty, and holding the tag of `input-1`, which a pruned creature
    // would drop: a wrongful write-back would be visible.
    let mut tags = tagged();
    let before = tags.clone();
    assert!(!before.synapses.is_empty());
    let result = score_verified_prune(
        &plain(2),
        &options(),
        &mut tags,
        |_| Err::<CandidateScore, _>("boom".to_string()),
        || false,
    );
    assert!(matches!(result, Err(ScoreVerifiedError::Scorer(ref e)) if e == "boom"));
    assert_eq!(tags, before);
}

/// A non-empty sidecar over `plain(4)`: a tag on the weight-1.0 edge
/// (`input-0`, which survives), on the smallest tiny edge (`input-1`, which a
/// prune removes) and on the output neuron.
fn tagged() -> CompactionTags {
    let tag = |value: &str| {
        vec![CompactTag {
            name: "origin".to_string(),
            value: value.to_string(),
        }]
    };
    let mut tags = CompactionTags::default();
    tags.synapses.insert(
        ("input-0".to_string(), OUT.to_string(), None),
        tag("survivor"),
    );
    tags.synapses.insert(
        ("input-1".to_string(), OUT.to_string(), None),
        tag("candidate"),
    );
    tags.neurons.insert(OUT.to_string(), tag("output"));
    tags
}

#[test]
fn an_accepted_batch_drops_the_removed_edges_tags_and_keeps_the_rest() {
    // plain(4): edges input-1..4 (|w| 1e-6..4e-6) are all removed in one
    // accepted batch; input-0 (1.0) and the output neuron remain.
    let mut tags = tagged();
    let report =
        score_verified_prune(&plain(4), &options(), &mut tags, fewer_synapses, || false).unwrap();
    assert_eq!(report.outcome, CompactOutcome::Changed);
    let mut expected = tagged();
    expected
        .synapses
        .remove(&("input-1".to_string(), OUT.to_string(), None));
    assert_eq!(expected.synapses.len(), 1);
    assert_eq!(tags, expected);
}

/// `plain(4)` with a scorer that punishes losing `input-4`. The split tree is:
/// root `[1,2,3,4]` rejected (score call 2), first half `[1,2]` accepted (call
/// 3), second half `[3,4]` is the next trial (call 4 if it is reached).
fn first_half_accepted_then_trouble(
    calls: &Cell<usize>,
) -> impl FnMut(&CreatureExport) -> Result<CandidateScore, String> + '_ {
    move |c| {
        calls.set(calls.get() + 1);
        let mut inner = harmful_scorer("input-4");
        inner(c)
    }
}

#[test]
fn a_deadline_after_an_accepted_batch_leaves_the_callers_tags_untouched() {
    let calls = Cell::new(0usize);
    let mut tags = tagged();
    let before = tags.clone();
    // The deadline fires once the third score (the accepted first half) has
    // been taken, so the second half's trial compaction is refused.
    let result = score_verified_prune(
        &plain(4),
        &options(),
        &mut tags,
        first_half_accepted_then_trouble(&calls),
        || calls.get() >= 3,
    );
    assert!(matches!(
        result,
        Err(ScoreVerifiedError::Compact(
            CompactError::DeadlineExceeded { .. }
        ))
    ));
    // Guard against a vacuous pass: the first half really was scored.
    assert_eq!(calls.get(), 3);
    assert_eq!(tags, before);
}

#[test]
fn a_scorer_failure_after_an_accepted_batch_leaves_the_callers_tags_untouched() {
    let calls = Cell::new(0usize);
    let mut tags = tagged();
    let before = tags.clone();
    let result = score_verified_prune(
        &plain(4),
        &options(),
        &mut tags,
        |c| {
            let score = first_half_accepted_then_trouble(&calls)(c)?;
            if calls.get() >= 4 {
                return Err("late failure".to_string());
            }
            Ok(score)
        },
        || false,
    );
    assert!(matches!(result, Err(ScoreVerifiedError::Scorer(ref e)) if e == "late failure"));
    assert_eq!(calls.get(), 4);
    assert_eq!(tags, before);
}

/// Output 0 carries every guard case; output 1 has a single tiny inbound edge.
///
/// - `input-1 -> if-0` condition 1.0 and `input-2 -> if-0` condition -1e-4:
///   the condition role keeps its 1.0 edge, so the tiny one is removable;
/// - `input-0 -> if-0` positive 1.0 and `input-3 -> if-0` positive 2e-6: the
///   tiny positive edge is removable;
/// - `input-4 -> if-0` negative 5e-5, the only negative edge: the last of its
///   role, so it stays;
/// - `input-5 -> if-0` untyped 1e-6: untyped into an IF, pinned;
/// - `input-6 -> output-1` 3e-6, the only inbound of `output-1`: stays;
/// - `input-7 -> output-0` 2e-6, named frozen by the caller: stays;
/// - `input-8 -> output-0` exact `0.0`: belongs to the exact pass, stays;
/// - `input-9 -> output-0` 4e-6 and `input-10 -> output-0` -6e-6: plain tiny
///   edges, removable, and `output-0` also keeps `if-0 -> output-0` at 1.0.
fn pinned_edges_creature() -> CreatureExport {
    CreatureExport {
        input: 11,
        output: 2,
        neurons: vec![
            neuron("hidden", "if-0", 0.0, "IF"),
            neuron("output", "output-0", 0.0, "IDENTITY"),
            neuron("output", "output-1", 0.0, "IDENTITY"),
        ],
        synapses: vec![
            syn("input-1", "if-0", 1.0, Some("condition")),
            syn("input-2", "if-0", -1e-4, Some("condition")),
            syn("input-0", "if-0", 1.0, Some("positive")),
            syn("input-3", "if-0", 2e-6, Some("positive")),
            syn("input-4", "if-0", 5e-5, Some("negative")),
            syn("input-5", "if-0", 1e-6, None),
            syn("input-6", "output-1", 3e-6, None),
            syn("input-7", "output-0", 2e-6, None),
            syn("input-8", "output-0", 0.0, None),
            syn("input-9", "output-0", 4e-6, None),
            syn("input-10", "output-0", -6e-6, None),
            syn("if-0", "output-0", 1.0, None),
        ],
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

#[test]
fn only_the_unpinned_tiny_edges_are_nominated_and_accepted() {
    let input = pinned_edges_creature();
    let mut o = options();
    o.frozen_synapses = vec![key("input-7", "output-0", SynapseType::Standard)];
    let report = run(&input, &o, fewer_synapses);
    // Removable edges ordered by |weight| ascending (ties in original order):
    // 2e-6 input-3 positive, 4e-6 input-9, 6e-6 input-10, 1e-4 input-2 condition.
    let removable = vec![
        key("input-3", "if-0", SynapseType::Positive),
        key("input-9", "output-0", SynapseType::Standard),
        key("input-10", "output-0", SynapseType::Standard),
        key("input-2", "if-0", SynapseType::Condition),
    ];
    assert_eq!(report.candidates, 4);
    assert_eq!(report.accepted, removable);
    // All four go in one accepted batch, so one trial score.
    assert_eq!(report.candidate_scores, 1);
    // 12 edges, 4 removed by the prune; the trial's safe compaction also drops
    // the exact-zero `input-8` edge (the exact pass owns it): 12 - 4 - 1 = 7.
    assert_eq!(report.creature.synapses.len(), 7);
    for pinned in [
        ("input-4", "if-0"),
        ("input-5", "if-0"),
        ("input-6", "output-1"),
        ("input-7", "output-0"),
    ] {
        assert!(
            report
                .creature
                .synapses
                .iter()
                .any(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()) == pinned),
            "{pinned:?} must stay"
        );
    }
}

/// A recurrent creature (`forward_only: false`) with one genuine backward edge.
/// Neurons are listed hidden `h` first, then `output-0`, so `output-0 -> h` has
/// both ends listed with its source after its target: the shape
/// `compact_backward_synapse` treats as backward. `input-1 -> output-0` at
/// `1e-6` is the only prune candidate (the others are far above the threshold).
fn recurrent_creature() -> CreatureExport {
    let mut c = creature(
        2,
        vec![
            neuron("hidden", "h", 0.3, "TANH"),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        vec![
            syn("input-0", "h", 1.0, None),
            syn("h", OUT, 1.0, None),
            syn(OUT, "h", 0.5, None),
            syn("input-1", OUT, 1e-6, None),
        ],
    );
    c.forward_only = false;
    c
}

#[test]
fn a_recurrent_creature_keeps_its_backward_edge_under_a_feedback_loop() {
    let input = recurrent_creature();
    let mut o = options();
    o.feedback_loop = true;
    let report = run(&input, &o, fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.candidates, 1);
    assert_eq!(report.accepted, vec![plain_key("input-1")]);
    assert!(!report.creature.forward_only);
    assert_eq!(report.creature.synapses.len(), 3);
    let back = report
        .creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == OUT && s.to_uuid == "h")
        .expect("backward edge must stay");
    assert_eq!(back.weight, 0.5);
}

#[test]
fn without_a_feedback_loop_the_same_trial_also_sheds_the_backward_edge() {
    // Safe compaction's backward-synapse rule runs when `feedback_loop` is
    // false, so the backward edge goes too; only `input-1` is a *pruned*
    // candidate.
    let input = recurrent_creature();
    let mut o = options();
    o.feedback_loop = false;
    let report = run(&input, &o, fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted, vec![plain_key("input-1")]);
    assert_eq!(report.creature.synapses.len(), 2);
    assert!(
        !report
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == OUT && s.to_uuid == "h")
    );
}

/// `input` with a memetic record and a semantic version, so a test can see
/// which metadata a result keeps.
fn with_metadata(mut input: CreatureExport) -> CreatureExport {
    let mut memetic = MemeticExport::default();
    memetic.biases.insert(OUT.to_string(), 0.25);
    input.memetic = Some(memetic);
    input.semantic_version = Some("1.2.3".to_string());
    input
}

#[test]
fn a_changed_result_drops_the_memetic_record_when_the_safe_stage_changes_nothing() {
    // One output, edges 1.0, 0.5 and 1e-6: nothing for the Safe rules to do,
    // so the trial compaction is itself a NoOp. The accepted removal still
    // invalidates the memetic record, exactly as `CompactMode::Aggressive`
    // drops it for the same removal.
    let input = with_metadata(creature(
        3,
        vec![neuron("output", OUT, 0.0, "IDENTITY")],
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-1", OUT, 0.5, None),
            syn("input-2", OUT, 1e-6, None),
        ],
    ));
    let safe = compact_creature(
        &input,
        &CompactOptions {
            mode: CompactMode::Safe,
            feedback_loop: false,
        },
    )
    .unwrap();
    assert_eq!(
        safe.outcome,
        CompactOutcome::NoOp,
        "precondition: Safe-stable"
    );
    let aggressive = compact_creature(
        &input,
        &CompactOptions {
            mode: CompactMode::Aggressive {
                weight_threshold: 1e-3,
                frozen_synapses: vec![],
            },
            feedback_loop: false,
        },
    )
    .unwrap();
    assert_eq!(aggressive.outcome, CompactOutcome::Changed);
    assert_eq!(aggressive.creature.memetic, None);

    let report = run(&input, &options(), fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted, vec![plain_key("input-2")]);
    assert_eq!(report.creature.memetic, None);
    assert_eq!(report.creature.memetic, aggressive.creature.memetic);
    assert_eq!(report.creature.semantic_version.as_deref(), Some("1.2.3"));
    assert!(report.creature.forward_only);
}

#[test]
fn a_changed_result_drops_the_memetic_record_when_the_safe_stage_rewrites() {
    // The Safe stage drops the exact-zero edge; the tiny edge is then accepted.
    let input = with_metadata(zero_and_tiny());
    let report = run(&input, &options(), fewer_synapses);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted, vec![plain_key("input-2")]);
    assert_eq!(report.creature.memetic, None);
    assert_eq!(report.creature.semantic_version.as_deref(), Some("1.2.3"));
    assert!(report.creature.forward_only);
    assert_eq!(
        report.creature.synapses,
        vec![syn("input-0", OUT, 1.0, None)]
    );
}

#[test]
fn a_no_op_returns_the_memetic_record_untouched() {
    // A constant scorer accepts nothing: the input comes back as it was,
    // memetic record and semantic version included, for a Safe-stable input
    // and for one the Safe stage would rewrite.
    for input in [with_metadata(plain(2)), with_metadata(zero_and_tiny())] {
        let report = run(&input, &options(), |_| {
            Ok(CandidateScore {
                score: 0.0,
                out_of_sample: None,
            })
        });
        assert_eq!(report.outcome, CompactOutcome::NoOp);
        assert!(report.creature.memetic.is_some());
        assert_eq!(report.creature, input);
    }
}

/// `input-0` and `input-1` feed a hidden aggregate neuron `agg-0` (squash
/// `squash`) at weights `1.0` and `tiny`; `agg-0` feeds the output at 1.0, and
/// `input-2` feeds the output at the harmless tiny weight `2e-6`.
fn aggregate_creature(squash: &str, extra_agg_inputs: &[(&str, f64)]) -> CreatureExport {
    let mut synapses = vec![syn("input-0", "agg-0", 1.0, None)];
    for (from, weight) in extra_agg_inputs {
        synapses.push(syn(from, "agg-0", *weight, None));
    }
    synapses.push(syn("agg-0", OUT, 1.0, None));
    synapses.push(syn("input-2", OUT, 2e-6, None));
    creature(
        4,
        vec![
            neuron("hidden", "agg-0", 0.0, squash),
            neuron("output", OUT, 0.0, "IDENTITY"),
        ],
        synapses,
    )
}

/// Negative mean squared error against `input`'s own outputs over `records`,
/// with a `1e-9` reward per synapse removed, through the real forward pass.
fn mse_against(
    input: &CreatureExport,
    records: &'static [[f32; 4]],
) -> impl FnMut(&CreatureExport) -> Result<CandidateScore, String> + use<> {
    let targets: Vec<f32> = records.iter().map(|r| forward(input, r)).collect();
    move |c: &CreatureExport| {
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
    }
}

/// Runs the driver and asserts the aggregate's tiny edge survives while the
/// harmless tiny output edge goes: candidates `[agg tiny, output 2e-6]`
/// (|w| ascending); root batch rejected, first half (the aggregate edge)
/// rejected, second half accepted: 3 scores.
fn assert_aggregate_edge_kept(input: &CreatureExport, tiny_from: &str, tiny: f64) {
    const RECORDS: &[[f32; 4]] = &[[2.0, 1.0, 1.0, 1.0], [3.0, 1.0, -1.0, 1.0]];
    let report = run(input, &options(), mse_against(input, RECORDS));
    assert_eq!(report.candidates, 2);
    assert_eq!(report.candidate_scores, 3);
    assert_eq!(report.accepted, vec![plain_key("input-2")]);
    assert!(
        report
            .creature
            .synapses
            .contains(&syn(tiny_from, "agg-0", tiny, None))
    );
    assert!(!has_edge(&report.creature, "input-2"));
}

#[test]
fn a_tiny_edge_that_is_the_minimum_term_is_kept() {
    // MINIMUM over (1.0 * i0, 1e-6 * i1): with i0 = 2 or 3 and i1 = 1 the tiny
    // term ~1e-6 is the minimum; without it the minimum is i0 itself (2 or 3),
    // a squared error of 4 or 9. The weight is tiny; the contribution is not.
    let input = aggregate_creature("MINIMUM", &[("input-1", 1e-6)]);
    let r = [2.0, 1.0, 1.0, 1.0];
    assert!(
        forward(&input, &r).abs() < 1e-5,
        "min term is the tiny edge"
    );
    let mut without = input.clone();
    without.synapses.retain(|s| s.from_uuid != "input-1");
    assert!((forward(&without, &r) - 2.0).abs() < 1e-5);
    assert_aggregate_edge_kept(&input, "input-1", 1e-6);
}

#[test]
fn a_tiny_edge_that_counts_in_a_mean_is_kept() {
    // MEAN over (1.0 * i0, 1.0 * i3, 1e-6 * i1) divides by 3; without the tiny
    // edge it divides by 2. For i0 = 2, i3 = 1: (3 + 1e-6) / 3 ~ 1.0 against
    // 3 / 2 = 1.5, a squared error of 0.25.
    let input = aggregate_creature("MEAN", &[("input-3", 1.0), ("input-1", 1e-6)]);
    let r = [2.0, 1.0, 1.0, 1.0];
    assert!((forward(&input, &r) - 1.0).abs() < 1e-5);
    let mut without = input.clone();
    without.synapses.retain(|s| s.from_uuid != "input-1");
    assert!((forward(&without, &r) - 1.5).abs() < 1e-5);
    assert_aggregate_edge_kept(&input, "input-1", 1e-6);
}

#[test]
fn a_tiny_edge_that_never_wins_a_maximum_is_removed() {
    // Control for the two above: MAXIMUM over (1.0 * i0, 1e-6 * i1) with
    // i0 >= 2 never selects the tiny term, so removing it moves nothing and
    // both tiny edges go in the root batch: 1 score.
    const RECORDS: &[[f32; 4]] = &[[2.0, 1.0, 1.0, 1.0], [3.0, 1.0, -1.0, 1.0]];
    let input = aggregate_creature("MAXIMUM", &[("input-1", 1e-6)]);
    let report = run(&input, &options(), mse_against(&input, RECORDS));
    assert_eq!(report.candidates, 2);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.accepted.len(), 2);
    assert!(!has_edge(&report.creature, "input-1"));
    assert!(!has_edge(&report.creature, "input-2"));
}

// ---- Caller-measured contributions and the IF decision boundary ----------

fn ranked(
    c: &CreatureExport,
    contributions: &[SynapseContribution],
) -> neat_core::ScoreVerifiedReport {
    let mut tags = CompactionTags::default();
    score_verified_prune_ranked(
        c,
        &options(),
        contributions,
        &mut tags,
        fewer_synapses,
        || false,
    )
    .expect("ranked score-verified prune")
}

fn measured(from: &str, contribution: f64) -> SynapseContribution {
    SynapseContribution {
        key: plain_key(from),
        contribution,
    }
}

#[test]
fn a_tiny_weight_with_a_large_measured_contribution_is_never_offered() {
    // plain(4): edges input-1..4 of |w| 1e-6..4e-6, all under the 1e-3
    // threshold. input-1 is measured at 0.5 (a tiny weight on a large source),
    // which is not below the threshold, so it is not a candidate: 4 - 1 = 3.
    // fewer_synapses accepts the other three in one batch: 1 trial score.
    let report = ranked(&plain(4), &[measured("input-1", 0.5)]);
    assert_eq!(report.candidates, 3);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(
        report.accepted,
        vec![
            plain_key("input-2"),
            plain_key("input-3"),
            plain_key("input-4")
        ]
    );
    assert_eq!(
        report.creature.synapses,
        vec![
            syn("input-0", OUT, 1.0, None),
            syn("input-1", OUT, 1e-6, None)
        ]
    );
}

#[test]
fn a_nan_contribution_keeps_the_edge_out_of_the_candidates() {
    // An unmeasurable contribution cannot show the edge is small: 4 - 1 = 3.
    let report = ranked(&plain(4), &[measured("input-2", f64::NAN)]);
    assert_eq!(report.candidates, 3);
    assert!(has_edge(&report.creature, "input-2"));
    assert!(!has_edge(&report.creature, "input-1"));
}

#[test]
fn measured_contributions_order_the_candidates_ahead_of_weight() {
    // Ranks: input-4 measured 1e-7, input-2 |w| 2e-6, input-3 |w| 3e-6,
    // input-1 measured 9e-4 (still below the threshold, so still offered).
    // By |weight| alone the order would be input-1, 2, 3, 4.
    let report = ranked(
        &plain(4),
        &[measured("input-1", 9e-4), measured("input-4", 1e-7)],
    );
    assert_eq!(report.candidates, 4);
    assert_eq!(
        report.accepted,
        vec![
            plain_key("input-4"),
            plain_key("input-2"),
            plain_key("input-3"),
            plain_key("input-1")
        ]
    );
}

#[test]
fn no_contributions_answers_exactly_as_the_unranked_driver() {
    let input = if_creature();
    let unranked = run(&input, &options(), fewer_synapses);
    assert_eq!(ranked(&input, &[]), unranked);
}

/// [`if_creature`] with the tiny condition edge made the *smallest* candidate:
/// condition `i2 -> IF` 1e-7, positive sibling `i2 -> IF` 1e-6.
fn if_creature_smallest_condition() -> CreatureExport {
    let mut c = if_creature();
    c.synapses[1].weight = 1e-7;
    c
}

#[test]
fn an_if_condition_edge_is_batched_after_every_other_candidate() {
    // By |weight| the condition edge (1e-7) would come first. The decision
    // boundary rule puts it last, so acceptance order is positive, condition.
    let report = run(
        &if_creature_smallest_condition(),
        &options(),
        fewer_synapses,
    );
    assert_eq!(report.candidates, 2);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(
        report.accepted,
        vec![
            key("input-2", "if-0", SynapseType::Positive),
            key("input-2", "if-0", SynapseType::Condition)
        ]
    );
}

#[test]
fn a_measured_condition_edge_still_follows_a_larger_standard_candidate() {
    // The condition edge is measured at 1e-9, below the positive sibling's
    // |w| of 1e-6, and is still ordered after it.
    let report = ranked(
        &if_creature_smallest_condition(),
        &[SynapseContribution {
            key: key("input-2", "if-0", SynapseType::Condition),
            contribution: 1e-9,
        }],
    );
    assert_eq!(
        report.accepted,
        vec![
            key("input-2", "if-0", SynapseType::Positive),
            key("input-2", "if-0", SynapseType::Condition)
        ]
    );
}
