//! The paired score gate for observed-constant candidates (Issue #899).
//!
//! The scorer here is a test closure, so each expected outcome follows from
//! the score it returns: only a strictly higher candidate score is kept.

use std::convert::Infallible;

use neat_core::{
    CandidateScore, CompactOutcome, CreatureExport, NeuronExport, ObservedConstant,
    ObservedFoldScoreError, SynapseExport, fold_observed_constants, score_observed_constants,
};

fn fixture() -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![NeuronExport {
            id: None,
            neuron_type: "output".to_string(),
            uuid: "output-0".to_string(),
            bias: 0.5,
            squash: Some("IDENTITY".to_string()),
            tags: None,
            frozen: None,
        }],
        synapses: ["input-0", "input-1"]
            .iter()
            .map(|from| SynapseExport {
                from_uuid: (*from).to_string(),
                to_uuid: "output-0".to_string(),
                weight: 2.0,
                synapse_type: None,
                frozen: None,
            })
            .collect(),
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

const OBSERVED: [ObservedConstant; 1] = [ObservedConstant {
    input: 0,
    value: 1.5,
}];

fn score(value: f64) -> CandidateScore {
    CandidateScore {
        score: value,
        out_of_sample: None,
    }
}

#[test]
fn a_strictly_higher_paired_score_keeps_the_candidate() {
    let original = fixture();
    let candidate = fold_observed_constants(&original, &OBSERVED).unwrap();
    assert!(candidate.changed());
    let mut calls = Vec::new();
    // Fewer synapses score higher: 2 edges -> -2, 1 edge -> -1.
    let report = score_observed_constants(
        &original,
        &OBSERVED,
        |c: &CreatureExport| {
            calls.push(c.synapses.len());
            Ok::<_, Infallible>(score(-(c.synapses.len() as f64)))
        },
        || false,
    )
    .unwrap();
    assert_eq!(calls, vec![2, 1], "baseline first, then the candidate");
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.creature, candidate.creature);
    assert_eq!(report.baseline, score(-2.0));
    assert_eq!(report.candidate, Some(score(-1.0)));
}

#[test]
fn an_equal_or_lower_paired_score_keeps_the_original() {
    let original = fixture();
    for candidate_score in [0.0, -1.0] {
        let report = score_observed_constants(
            &original,
            &OBSERVED,
            |c: &CreatureExport| {
                let value = if c.synapses.len() == 2 {
                    0.0
                } else {
                    candidate_score
                };
                Ok::<_, Infallible>(score(value))
            },
            || false,
        )
        .unwrap();
        assert_eq!(report.outcome, CompactOutcome::NoOp, "{candidate_score}");
        assert_eq!(report.creature, original);
        assert_eq!(report.candidate, Some(score(candidate_score)));
    }
}

#[test]
fn a_worse_held_out_score_keeps_the_original() {
    let original = fixture();
    let report = score_observed_constants(
        &original,
        &OBSERVED,
        |c: &CreatureExport| {
            let (s, held_out) = if c.synapses.len() == 2 {
                (0.0, 1.0)
            } else {
                (1.0, 0.5)
            };
            Ok::<_, Infallible>(CandidateScore {
                score: s,
                out_of_sample: Some(held_out),
            })
        },
        || false,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, original);
}

#[test]
fn no_candidate_means_one_baseline_score_and_no_change() {
    let original = fixture();
    let mut calls = 0;
    let report = score_observed_constants(
        &original,
        &[],
        |_: &CreatureExport| {
            calls += 1;
            Ok::<_, Infallible>(score(1.0))
        },
        || false,
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.candidate, None);
    assert_eq!(report.creature, original);
}

#[test]
fn an_invalid_observation_or_a_failing_scorer_returns_no_creature() {
    let original = fixture();
    let bad = [ObservedConstant {
        input: 9,
        value: 1.0,
    }];
    let refused = score_observed_constants(
        &original,
        &bad,
        |_: &CreatureExport| Ok::<_, Infallible>(score(0.0)),
        || false,
    );
    assert!(matches!(
        refused,
        Err(ObservedFoldScoreError::Observation(_))
    ));

    let failed = score_observed_constants(
        &original,
        &OBSERVED,
        |_: &CreatureExport| Err::<CandidateScore, _>("scorer down"),
        || false,
    );
    assert!(matches!(failed, Err(ObservedFoldScoreError::Score(_))));
}
