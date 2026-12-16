//! Dropping a MINIMUM or MAXIMUM input that never changes the aggregate (Issue #902).
//!
//! Expected edges are derived by hand beside each fixture. The independent
//! oracle is the production forward pass: the creature before and after is
//! compiled and activated on a grid of records inside the claimed ranges
//! (endpoints included), and the outputs must agree bit for bit. Trace tests
//! use the traced records themselves as that grid.

use std::convert::Infallible;

use neat_core::{
    AggregateDominanceError, AggregateDominanceScoreError, AggregateTrace, CandidateScore,
    CompactOutcome, CreatureExport, NeuronExport, ObservedRange, ScoreVerifiedError, SynapseExport,
    compile_creature, drop_dominated_aggregate_inputs, score_dominated_aggregate_inputs,
};

fn neuron(neuron_type: &str, uuid: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: squash.map(str::to_string),
        tags: None,
        frozen: None,
    }
}

fn synapse(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
        frozen: None,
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
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
    assert!(result.changed());
    assert!(result.corpus_dependent());
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].to_uuid, "output-0");
    assert_eq!(result.dropped[0].dominated_by.as_deref(), Some("input-1"));
    assert!(result.dropped[0].corpus_dependent);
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
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
    assert!(!result.changed());
    assert!(!result.corpus_dependent());
    assert_eq!(result.creature, original);
}

#[test]
fn an_unbounded_input_never_drops() {
    let original = min_fixture();
    let without = [rng("input-1", 0.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &without, &[], false).unwrap();
    assert!(!result.changed());
    assert_eq!(result.creature, original);
    let with = [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)];
    assert!(
        drop_dominated_aggregate_inputs(&original, &with, &[], false)
            .unwrap()
            .changed()
    );
}

#[test]
fn a_nonzero_tie_drops_but_a_zero_tie_is_kept() {
    // [1,2] vs [0,1]: h = 1 and lo 1 == h, a nonzero tie, bit-identical.
    let ranges = [rng("input-0", 1.0, 2.0), rng("input-1", 0.0, 1.0)];
    let tie = drop_dominated_aggregate_inputs(&min_fixture(), &ranges, &[], false).unwrap();
    assert_eq!(edges(&tie.creature), vec![("input-1", "output-0")]);
    assert_same_outputs(
        &min_fixture(),
        &tie.creature,
        &grid(&[1.0, 1.5, 2.0], &[0.0, 0.5, 1.0]),
    );

    // [0,1] vs [-1,0]: h = 0 and lo 0 == h, a zero tie whose sign could differ.
    let zero = [rng("input-0", 0.0, 1.0), rng("input-1", -1.0, 0.0)];
    let kept = drop_dominated_aggregate_inputs(&min_fixture(), &zero, &[], false).unwrap();
    assert!(!kept.changed());
    assert_eq!(kept.creature, min_fixture());
}

#[test]
fn identical_constant_inputs_leave_exactly_one() {
    // Both [1,1]: h = 1, the first is kept, the second ties at nonzero 1 and drops.
    let original = min_fixture();
    let ranges = [rng("input-0", 1.0, 1.0), rng("input-1", 1.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-1");
    assert_eq!(result.dropped[0].dominated_by.as_deref(), Some("input-0"));
    assert_eq!(edges(&result.creature), vec![("input-0", "output-0")]);
    assert_same_outputs(&original, &result.creature, &grid(&[1.0], &[1.0]));
}

#[test]
fn a_maximum_input_that_is_always_smaller_is_dropped() {
    // Products [-3,-2] and [-1,1]: l = -1 (input-1), input-0 hi -2 < -1.
    let original = aggregate("MAXIMUM", 1.0, 1.0);
    let ranges = [rng("input-0", -3.0, -2.0), rng("input-1", -1.0, 1.0)];
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].dominated_by.as_deref(), Some("input-1"));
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
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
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
    let result = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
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
    let result = drop_dominated_aggregate_inputs(&original, &[], &[], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "h");
    assert_eq!(result.dropped[0].dominated_by.as_deref(), Some("c"));
    assert!(!result.dropped[0].corpus_dependent);
    assert!(!result.corpus_dependent());
    // The drop orphans h and input-0 -> h, so Safe compaction rewrote the
    // candidate and the unscored path is closed.
    assert!(!result.compaction.is_empty());
    assert!(result.requires_scoring());
    assert!(result.creature.synapses.iter().all(|s| s.from_uuid != "h"));
    for x in [-50.0_f32, -1.0, 0.0, 3.0, 50.0] {
        assert_eq!(run(&original, &[x, 0.0]), run(&result.creature, &[x, 0.0]));
    }
}

#[test]
fn a_backward_read_is_widened_by_the_initial_zero() {
    // Forward listing: h in [0.6,0.9], product [-0.9,-0.6] < l = -0.5, so it drops.
    let ranges = [rng("h", 0.6, 0.9), rng("input-1", -0.5, 0.5)];
    let forward =
        drop_dominated_aggregate_inputs(&hidden_fixture(true), &ranges, &[], false).unwrap();
    assert!(forward.changed());
    // Listed after the output, the read is backward and may see 0: product [-0.9,0],
    // hi 0 is not below -0.5, so nothing drops.
    let original = hidden_fixture(false);
    let backward = drop_dominated_aggregate_inputs(&original, &ranges, &[], false).unwrap();
    assert!(!backward.changed());
    assert_eq!(backward.creature, original);
}

#[test]
fn invalid_ranges_and_creatures_are_refused_with_the_uuid_named() {
    let original = min_fixture();
    let good = [rng("input-0", 2.0, 3.0), rng("input-1", 0.0, 1.0)];
    assert!(drop_dominated_aggregate_inputs(&original, &good, &[], false).is_ok());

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
        match drop_dominated_aggregate_inputs(&original, &ranges, &[], false) {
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
        drop_dominated_aggregate_inputs(&broken, &good, &[], false),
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
        &[],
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
        &[],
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
        &[],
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
        &[],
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

// ---- Trace route -----------------------------------------------------------

fn trace(target: &str, sources: &[&str], records: &[&[f32]]) -> AggregateTrace {
    AggregateTrace {
        target: target.to_string(),
        sources: sources.iter().map(|s| s.to_string()).collect(),
        records: records.iter().map(|r| r.to_vec()).collect(),
    }
}

fn pair_trace(records: &[&[f32]]) -> AggregateTrace {
    trace("output-0", &["input-0", "input-1"], records)
}

/// Both inputs are the observations themselves, so a record is also the activation input.
fn assert_same_on_records(before: &CreatureExport, after: &CreatureExport, records: &[&[f32]]) {
    for record in records {
        assert_eq!(run(before, record), run(after, record), "record {record:?}");
    }
}

const DOMINATED: [&[f32]; 3] = [&[3.0, 1.0], &[2.0, 0.5], &[5.0, -1.0]];

#[test]
fn a_trace_drops_a_minimum_input_that_is_never_the_smallest() {
    // Weights 1: input-0's product exceeds input-1's on all three records, so the
    // minimum is input-1's product every time. Removing input-0 leaves 1, 0.5, -1.
    let original = min_fixture();
    let t = pair_trace(&DOMINATED);
    let result = drop_dominated_aggregate_inputs(&original, &[], &[t], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].dominated_by, None);
    assert!(result.dropped[0].corpus_dependent);
    assert!(result.corpus_dependent());
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_on_records(&original, &result.creature, &DOMINATED);
}

#[test]
fn one_record_where_the_input_is_smaller_keeps_both_inputs() {
    // Same fixture with the first record changed to [0.2, 1]: input-0 is the strict
    // minimum there, so neither input can go (removing input-1 changes records 2 and 3).
    let original = min_fixture();
    let records: [&[f32]; 3] = [&[0.2, 1.0], &[2.0, 0.5], &[5.0, -1.0]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert!(!result.changed());
    assert_eq!(result.creature, original);
}

#[test]
fn a_nonzero_tie_in_a_trace_still_drops() {
    // Record [2, 2] ties at 2: input-0 selects 2, input-1 alone also gives 2, the same bits.
    let original = min_fixture();
    let records: [&[f32]; 2] = [&[2.0, 2.0], &[3.0, 1.0]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_same_on_records(&original, &result.creature, &records);
}

#[test]
fn a_signed_zero_tie_keeps_the_input_that_selects_the_negative_zero() {
    // [-0.0, +0.0] with input-0 first: the original selects -0.0 (0.0 < -0.0 is false).
    // Dropping input-0 would select +0.0, different bits, so input-0 stays; input-1
    // is the redundant one (alone, input-0 gives -0.0 and 1, matching the original). The output adds the
    // bias (-0.0 + 0.0 = +0.0), which hides the sign, so only the decision is asserted.
    let original = min_fixture();
    let records: [&[f32]; 2] = [&[-0.0, 0.0], &[1.0, 3.0]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-1");
    assert_eq!(edges(&result.creature), vec![("input-0", "output-0")]);
}

#[test]
fn a_nan_observation_never_wins_so_the_input_still_drops() {
    // Record [NaN, 1]: NaN < INFINITY is false, so the minimum is input-1's 1, and
    // removing input-0 gives 1 as well. Record [4, 2] is ordinary domination.
    let original = min_fixture();
    let records: [&[f32]; 2] = [&[f32::NAN, 1.0], &[4.0, 2.0]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_same_on_records(&original, &result.creature, &records);
}

#[test]
fn identical_traced_inputs_leave_exactly_one() {
    // Every record reads the same value on both inputs: removing input-0 leaves the
    // same selection, then the last input is never removed.
    let original = min_fixture();
    let records: [&[f32]; 3] = [&[1.0, 1.0], &[-2.0, -2.0], &[0.5, 0.5]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_on_records(&original, &result.creature, &records);
}

#[test]
fn a_trace_drops_a_maximum_input_that_is_never_the_largest() {
    // input-0 is below input-1 on every record (1<3, -2<0, 0<0.5), so the maximum is
    // input-1's product each time.
    let original = aggregate("MAXIMUM", 1.0, 1.0);
    let records: [&[f32]; 3] = [&[1.0, 3.0], &[-2.0, 0.0], &[0.0, 0.5]];
    let result =
        drop_dominated_aggregate_inputs(&original, &[], &[pair_trace(&records)], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(result.dropped[0].from_uuid, "input-0");
    assert_eq!(result.dropped[0].dominated_by, None);
    assert_eq!(edges(&result.creature), vec![("input-1", "output-0")]);
    assert_same_on_records(&original, &result.creature, &records);
}

#[test]
fn a_malformed_trace_is_refused_naming_the_target() {
    let original = min_fixture();
    let hidden = hidden_fixture(true);
    let ok: [&[f32]; 1] = [&[3.0, 1.0]];
    let both = ["input-0", "input-1"];
    let valid = trace("output-0", &both, &ok);
    assert!(
        drop_dominated_aggregate_inputs(&original, &[], std::slice::from_ref(&valid), false)
            .is_ok()
    );

    let cases: Vec<(&CreatureExport, Vec<AggregateTrace>, &str)> = vec![
        (&original, vec![trace("ghost", &both, &ok)], "ghost"),
        (&hidden, vec![trace("h", &["input-0"], &[&[1.0]])], "h"),
        (
            &original,
            vec![trace("output-0", &["input-0"], &[&[3.0]])],
            "output-0",
        ),
        (
            &original,
            vec![trace(
                "output-0",
                &["input-0", "input-1", "input-2"],
                &[&[3.0, 1.0, 0.0]],
            )],
            "output-0",
        ),
        (
            &original,
            vec![trace(
                "output-0",
                &["input-0", "input-1", "input-1"],
                &[&[3.0, 1.0, 1.0]],
            )],
            "output-0",
        ),
        (&original, vec![trace("output-0", &both, &[])], "output-0"),
        (
            &original,
            vec![trace("output-0", &both, &[&[3.0, 1.0], &[2.0]])],
            "output-0",
        ),
        (&original, vec![valid.clone(), valid], "output-0"),
    ];
    for (creature, traces, uuid) in cases {
        match drop_dominated_aggregate_inputs(creature, &[], &traces, false) {
            Err(AggregateDominanceError::Trace(message)) => {
                assert!(message.contains(uuid), "{message}");
            }
            other => panic!("expected a trace refusal, got {other:?}"),
        }
    }
}

#[test]
fn a_scorer_that_prefers_fewer_synapses_keeps_a_trace_drop() {
    let original = min_fixture();
    let report = score_dominated_aggregate_inputs(
        &original,
        &[],
        &[pair_trace(&DOMINATED)],
        false,
        |c: &CreatureExport| Ok::<_, Infallible>(score(-(c.synapses.len() as f64))),
        || false,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert_eq!(report.creature.synapses.len(), 1);
    assert_eq!(report.dropped.len(), 1);
    assert_eq!(report.dropped[0].dominated_by, None);
}

/// Two outputs. Output-0 is MAXIMUM over constant 1 (weight 2) and LOGISTIC h (weight 1), so
/// the h edge drops on profile and constant bounds alone. h also feeds output-1, so the
/// drop orphans nothing (h reaches output-1 at a negligible 1e-20). Output-1 is a rounding-sensitive chain: a = 2 * input-0,
/// b = a + 1 (IDENTITY hiddens), and output-1 = b - 16777216. At input-0 = 8388608 the
/// f32 forward pass rounds b to 16777216, so output-1 is ~0; folding b into the output
/// bias gives -16777215 + a = ~1.
fn rounding_sensitive(with_chain: bool) -> CreatureExport {
    let mut neurons = vec![
        neuron("constant", "constant-0", 1.0, None),
        neuron("hidden", "h", 0.0, Some("LOGISTIC")),
        neuron("output", "output-0", 0.0, Some("MAXIMUM")),
        neuron("output", "output-1", 0.0, Some("IDENTITY")),
    ];
    let mut synapses = vec![
        synapse("input-0", "h", 1.0),
        synapse("constant-0", "output-0", 2.0),
        synapse("h", "output-0", 1.0),
        synapse("h", "output-1", 1e-20),
    ];
    if with_chain {
        neurons.insert(2, neuron("hidden", "a", 0.0, Some("IDENTITY")));
        neurons.insert(3, neuron("hidden", "b", 1.0, Some("IDENTITY")));
        neurons[5].bias = -16_777_216.0;
        synapses.push(synapse("input-0", "a", 2.0));
        synapses.push(synapse("a", "b", 1.0));
        synapses.push(synapse("b", "output-1", 1.0));
    }
    let mut c = creature(1, neurons, synapses);
    c.output = 2;
    c
}

fn run_all(c: &CreatureExport, inputs: &[f32]) -> Vec<u32> {
    compile_creature(c)
        .unwrap()
        .activate(inputs, c.output)
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn a_profile_only_drop_that_needs_no_compaction_is_exact_and_unscored() {
    let original = rounding_sensitive(false);
    let result = drop_dominated_aggregate_inputs(&original, &[], &[], false).unwrap();
    assert_eq!(result.dropped.len(), 1);
    assert_eq!(
        (
            result.dropped[0].from_uuid.as_str(),
            result.dropped[0].to_uuid.as_str()
        ),
        ("h", "output-0")
    );
    assert!(!result.corpus_dependent());
    assert!(result.compaction.is_empty(), "{:?}", result.compaction);
    assert!(!result.requires_scoring());
    for x in [-50.0_f32, 0.0, 3.0, 8_388_608.0] {
        assert_eq!(run_all(&original, &[x]), run_all(&result.creature, &[x]));
    }
}

#[test]
fn a_profile_only_drop_cannot_smuggle_a_rounding_changing_rewrite_past_the_scorer() {
    let original = rounding_sensitive(true);
    let x = [8_388_608.0_f32];
    // Original f32 path: b = 2*8388608 + 1 rounds to 16777216, so output-1 is ~0.
    assert!(f32::from_bits(run_all(&original, &x)[1]).abs() < 0.5);

    let result = drop_dominated_aggregate_inputs(&original, &[], &[], false).unwrap();
    assert!(
        !result.corpus_dependent(),
        "the drop itself is profile-proven"
    );
    // Safe compaction folded the identity chain and changed output-1, so the
    // result must say it needs scoring.
    assert!((f32::from_bits(run_all(&result.creature, &x)[1]) - 1.0).abs() < 0.5);
    assert!(!result.compaction.is_empty());
    assert!(result.requires_scoring());

    // Through the scored gate, a scorer that sees the changed prediction rejects it.
    let report = score_dominated_aggregate_inputs(
        &original,
        &[],
        &[],
        false,
        |c| {
            let v = f32::from_bits(run_all(c, &x)[1]);
            Ok::<_, Infallible>(CandidateScore {
                score: -f64::from(v),
                out_of_sample: None,
            })
        },
        || false,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, original);
}
