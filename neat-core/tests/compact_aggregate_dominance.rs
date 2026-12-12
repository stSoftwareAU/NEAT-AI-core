//! Dropping a MINIMUM or MAXIMUM input that never changes the aggregate (Issue #902).
//!
//! Expected edges are derived by hand beside each fixture. The independent
//! oracle is the production forward pass: the creature before and after is
//! compiled and activated on a grid of records inside the claimed ranges
//! (endpoints included), and the outputs must agree bit for bit.

use std::convert::Infallible;

use neat_core::{
    AggregateDominanceError, AggregateDominanceScoreError, CandidateScore, CompactOutcome,
    CreatureExport, NeuronExport, ObservedRange, ScoreVerifiedError, SynapseExport,
    compile_creature, drop_dominated_aggregate_inputs, score_dominated_aggregate_inputs,
};

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: squash.map(str::to_string),
    }
}

fn synapse(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
    }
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
        forward_only: false,
        memetic: None,
    }
}

fn rng(uuid: &str, min: f32, max: f32) -> ObservedRange {
    ObservedRange {
        uuid: uuid.to_string(),
        min,
        max,
    }
}

/// One aggregate output over `input-0` and `input-1`, weights `w0` and `w1`.
fn aggregate(squash: &str, w0: f64, w1: f64) -> CreatureExport {
    creature(
        2,
        vec![neuron("output", "output-0", 0.0, Some(squash))],
        vec![
            synapse("input-0", "output-0", w0),
            synapse("input-1", "output-0", w1),
        ],
    )
}

fn edges(c: &CreatureExport) -> Vec<(&str, &str)> {
    c.synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect()
}

fn run(c: &CreatureExport, inputs: &[f32]) -> u32 {
    compile_creature(c).unwrap().activate(inputs, c.output)[0].to_bits()
}

fn assert_same_outputs(before: &CreatureExport, after: &CreatureExport, grid: &[[f32; 2]]) {
    for record in grid {
        assert_eq!(run(before, record), run(after, record), "record {record:?}");
    }
}

fn grid(a: &[f32], b: &[f32]) -> Vec<[f32; 2]> {
    a.iter()
        .flat_map(|&x| b.iter().map(move |&y| [x, y]))
        .collect()
}

/// MINIMUM over input-0 in [2,3] and input-1 in [0,1].
fn min_fixture() -> CreatureExport {
    aggregate("MINIMUM", 1.0, 1.0)
}

#[test]
fn a_minimum_input_that_is_always_larger_is_dropped() {
    // Products [2,3] and [0,1]: h = 1 (input-1), input-0 lo 2 > 1, so it drops.
    let original = min_fixture();
    let ranges = [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert!(result.changed());
    assert!(result.corpus_dependent());
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].to_uuid, "output-0");
    assert_eq!(result.dropped[0].dominated_by, "input-1");
    assert!(result.dropped[0].uses_observed_range);
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_outputs(
        &original,
        &result.creature,
        &grid(&[2.0, 2.5, 3.0], &[0.0, 0.5, 1.0]),
    );
}

#[test]
fn overlapping_ranges_drop_nothing() {
    // input-0 [0.5,3] reaches below h = 1, so it may be the minimum.
    let original = min_fixture();
    let ranges = [rng("input-0", 0.5, 3.0), rng("input-1", 0.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert!(!result.changed());
    assert!(!result.corpus_dependent());
    assert_eq!(result.creature, original);
}

#[test]
fn an_unbounded_input_never_drops() {
    let original = min_fixture();
    let without = [rng("input-1", 0.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &without, false).unwrap();
    assert!(!result.changed());
    assert_eq!(result.creature, original);
    let with = [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)];
    assert!(
        drop_dominated_aggregate_inputs(&original, &with, false)
            .unwrap()
            .changed()
    );
}

#[test]
fn a_nonzero_tie_drops_but_a_zero_tie_is_kept() {
    // [1,2] vs [0,1]: h = 1 and lo 1 == h, a nonzero tie, bit-identical.
    let ranges = [rng("input-0", 1.0, 2.0), rng("input-1", 0.0, 1.0)];
    let tie = drop_dominated_aggregate_inputs(&min_fixture(), &ranges, false).unwrap();
    assert_eq!(edges(&tie.creature), vec![("input-1", "output-0")]);
    assert_same_outputs(
        &min_fixture(),
        &tie.creature,
        &grid(&[1.0, 1.5, 2.0], &[0.0, 0.5, 1.0]),
    );

    // [0,1] vs [-1,0]: h = 0 and lo 0 == h, a zero tie whose sign could differ.
    let zero = [rng("input-0", 0.0, 1.0), rng("input-1", -1.0, 0.0)];
    let kept = drop_dominated_aggregate_inputs(&min_fixture(), &zero, false).unwrap();
    assert!(!kept.changed());
    assert_eq!(kept.creature, min_fixture());
}

#[test]
fn identical_constant_inputs_leave_exactly_one() {
    // Both [1,1]: h = 1, the first is kept, the second ties at nonzero 1 and drops.
    let original = min_fixture();
    let ranges = [rng("input-0", 1.0, 1.0), rng("input-1", 1.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-1");
    assert_eq!(result.dropped[0].dominated_by, "input-0");
    assert_eq!(edges(&result.creature), vec![("input-0", "output-0")]);
    assert_same_outputs(&original, &result.creature, &grid(&[1.0], &[1.0]));
}

#[test]
fn a_maximum_input_that_is_always_smaller_is_dropped() {
    // Products [-3,-2] and [-1,1]: l = -1 (input-1), input-0 hi -2 < -1.
    let original = aggregate("MAXIMUM", 1.0, 1.0);
    let ranges = [rng("input-0", -3.0, -2.0), rng("input-1", -1.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].dominated_by, "input-1");
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_outputs(
        &original,
        &result.creature,
        &grid(&[-3.0, -2.5, -2.0], &[-1.0, 0.0, 1.0]),
    );
}

#[test]
fn a_negative_weight_flips_the_product_bound() {
    // input-0 in [2,3] with weight -1 gives [-3,-2], dominated by [-1,1].
    let original = aggregate("MAXIMUM", -1.0, 1.0);
    let ranges = [rng("input-0", 2.0, 3.0), rng("input-1", -1.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_outputs(
        &original,
        &result.creature,
        &grid(&[2.0, 2.5, 3.0], &[-1.0, 0.0, 1.0]),
    );
}

/// `h` (LOGISTIC, fed by input-0) feeds a MAXIMUM output with weight -1 beside
/// input-1; `h_first` selects whether `h` is listed before or after the output.
fn hidden_fixture(h_first: bool) -> CreatureExport {
    let h = neuron("hidden", "h", 0.0, Some("LOGISTIC"));
    let out = neuron("output", "output-0", 0.0, Some("MAXIMUM"));
    let neurons = if h_first { vec![h, out] } else { vec![out, h] };
    creature(
        2,
        neurons,
        vec![
            synapse("input-0", "h", 1.0),
            synapse("h", "output-0", -1.0),
            synapse("input-1", "output-0", 1.0),
        ],
    )
}

#[test]
fn a_hidden_neuron_with_a_dominated_output_edge_is_removed() {
    // h in [0.6,0.9] gives product [-0.9,-0.6]; input-1 gives [-0.5,0.5], l = -0.5,
    // and hi -0.6 < -0.5, so the edge drops and h is left with no outward edge.
    let original = hidden_fixture(true);
    let ranges = [rng("h", 0.6, 0.9), rng("input-1", -0.5, 0.5)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "h");
    assert!(result.corpus_dependent());
    assert!(result.creature.neurons.iter().all(|n| n.uuid != "h"));
    assert!(result.creature.synapses.iter().all(|s| s.to_uuid != "h"));
    // logistic(x) lies in [0.6,0.9] for x in [0.405,2.197]: 0.5, 1 and 2 qualify.
    assert_same_outputs(
        &original,
        &result.creature,
        &grid(&[0.5, 1.0, 2.0], &[-0.5, 0.0, 0.5]),
    );
}

#[test]
fn a_squash_profile_and_a_constant_alone_prove_a_drop_exactly() {
    // constant 2 gives [2,2]; LOGISTIC h is in [0,1] whatever input-0 is; MAXIMUM l = 2,
    // and hi 1 < 2, so the h edge drops with no caller range.
    let original = creature(
        1,
        vec![
            neuron("constant", "c", 2.0, None),
            neuron("hidden", "h", 0.0, Some("LOGISTIC")),
            neuron("output", "output-0", 0.0, Some("MAXIMUM")),
        ],
        vec![
            synapse("input-0", "h", 1.0),
            synapse("c", "output-0", 1.0),
            synapse("h", "output-0", 1.0),
        ],
    );
    let result = drop_dominated_aggregate_inputs(&original, &[], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "h");
    assert_eq!(result.dropped[0].dominated_by, "c");
    assert!(!result.dropped[0].uses_observed_range);
    assert!(!result.corpus_dependent());
    assert!(result.creature.synapses.iter().all(|s| s.from_uuid != "h"));
    for x in [-50.0_f32, -1.0, 0.0, 3.0, 50.0] {
        assert_eq!(run(&original, &[x, 0.0]), run(&result.creature, &[x, 0.0]));
    }
}

#[test]
fn a_backward_read_is_widened_by_the_initial_zero() {
    // Forward listing: h in [0.6,0.9], product [-0.9,-0.6] < l = -0.5, so it drops.
    let ranges = [rng("h", 0.6, 0.9), rng("input-1", -0.5, 0.5)];
    let forward = drop_dominated_aggregate_inputs(&hidden_fixture(true), &ranges, false).unwrap();
    assert!(forward.changed());
    // Listed after the output, the read is backward and may see 0: product [-0.9,0],
    // hi 0 is not below -0.5, so nothing drops.
    let original = hidden_fixture(false);
    let backward = drop_dominated_aggregate_inputs(&original, &ranges, false).unwrap();
    assert!(!backward.changed());
    assert_eq!(backward.creature, original);
}

#[test]
fn invalid_ranges_and_creatures_are_refused_with_the_uuid_named() {
    let original = min_fixture();
    let good = [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)];
    assert!(drop_dominated_aggregate_inputs(&original, &good, false).is_ok());

    let cases: Vec<(Vec<ObservedRange>, &str)> = vec![
        (vec![rng("ghost", 0.0, 1.0)], "ghost"),
        (vec![rng("input-2", 0.0, 1.0)], "input-2"),
        (vec![rng("input-0", 3.0, 2.0)], "input-0"),
        (vec![rng("input-0", f32::NAN, 2.0)], "input-0"),
        (vec![rng("input-1", 0.0, f32::INFINITY)], "input-1"),
        (
            vec![rng("input-0", 0.0, 1.0), rng("input-0", 0.0, 2.0)],
            "input-0",
        ),
    ];
    for (ranges, uuid) in cases {
        match drop_dominated_aggregate_inputs(&original, &ranges, false) {
            Err(AggregateDominanceError::Range(e)) => {
                assert!(e.to_string().contains(uuid), "{e}");
                assert!(e.to_string().starts_with("invalid range:"), "{e}");
            }
            other => panic!("expected a range refusal, got {other:?}"),
        }
    }

    let mut broken = original.clone();
    broken.neurons[0].squash = Some("NOT_A_SQUASH".to_string());
    assert!(matches!(
        drop_dominated_aggregate_inputs(&broken, &good, false),
        Err(AggregateDominanceError::InvalidCreature(_))
    ));
}

fn score(value: f64) -> CandidateScore {
    CandidateScore {
        score: value,
        out_of_sample: None,
    }
}

fn gate_ranges() -> [ObservedRange; 2] {
    [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)]
}

#[test]
fn a_scorer_that_prefers_fewer_synapses_keeps_the_drop() {
    let original = min_fixture();
    let mut calls = Vec::new();
    // 2 synapses score -2, the candidate's 1 scores -1.
    let report = score_dominated_aggregate_inputs(
        &original,
        &gate_ranges(),
        false,
        |c: &CreatureExport| {
            calls.push(c.synapses.len());
            Ok::<_, Infallible>(score(-(c.synapses.len() as f64)))
        },
        || false,
    )
    .unwrap();
    assert_eq!(calls, vec![2, 1]);
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.baseline, score(-2.0));
    assert_eq!(report.candidate, Some(score(-1.0)));
    assert_eq!(report.creature.synapses.len(), 1);
    assert_eq!(report.dropped.len(), 1);
    assert_eq!(report.dropped[0].from_uuid, "input-0");
}

#[test]
fn an_unchanged_score_keeps_the_original() {
    let original = min_fixture();
    let report = score_dominated_aggregate_inputs(
        &original,
        &gate_ranges(),
        false,
        |_: &CreatureExport| Ok::<_, Infallible>(score(0.0)),
        || false,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, original);
    assert_eq!(report.candidate, Some(score(0.0)));
    assert!(report.dropped.is_empty());
}

#[test]
fn nothing_to_drop_scores_the_baseline_once() {
    let original = min_fixture();
    let mut calls = 0;
    let report = score_dominated_aggregate_inputs(
        &original,
        &[],
        false,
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
fn a_failing_scorer_or_bad_range_returns_no_creature() {
    let original = min_fixture();
    let failed = score_dominated_aggregate_inputs(
        &original,
        &gate_ranges(),
        false,
        |_: &CreatureExport| Err::<CandidateScore, _>("scorer down"),
        || false,
    );
    assert!(matches!(
        failed,
        Err(AggregateDominanceScoreError::Score(
            ScoreVerifiedError::Scorer("scorer down")
        ))
    ));
    let refused = score_dominated_aggregate_inputs(
        &original,
        &[rng("ghost", 0.0, 1.0)],
        false,
        |_: &CreatureExport| Ok::<_, Infallible>(score(0.0)),
        || false,
    );
    assert!(matches!(
        refused,
        Err(AggregateDominanceScoreError::Dominance(
            AggregateDominanceError::Range(_)
        ))
    ));
}
