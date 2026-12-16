//! One uncompensated smooth-synapse deletion per candidate (Issue #917).
//!
//! Assertions are on observable outcomes: the proposed order and products, the
//! creatures the driver hands the scorer, and the crate's real forward pass.

use neat_core::compact_tags::CompactionTags;
use neat_core::{
    CandidateScore, CompactError, CompactOutcome, CreatureExport, MemeticExport, NeuronExport,
    SKIPPED_WEIGHT_BAND_HIGH, SKIPPED_WEIGHT_BAND_LOW, ScoreVerifiedError, SmoothDeletionError,
    SmoothDeletionScoreError, SmoothSynapseDeletion, SourceRange, SynapseExport, SynapseKey,
    SynapseType, compile_creature, delete_smooth_synapse, propose_smooth_synapse_deletions,
    score_smooth_synapse_deletions,
};

const OUT: &str = "output-0";

fn neuron(kind: &str, uuid: &str, bias: f64, squash: &str) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        bias,
        squash: Some(squash.to_string()),
        tags: None,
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

/// One output with `squash`, inputs `input-0..` each with a weight.
fn fan_in(squash: &str, weights: &[f64]) -> CreatureExport {
    creature(
        weights.len(),
        vec![neuron("output", OUT, 0.5, squash)],
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| syn(&format!("input-{i}"), OUT, *w, None))
            .collect(),
    )
}

fn range(source: &str, range: f64) -> SourceRange {
    SourceRange {
        source_uuid: source.to_string(),
        range,
    }
}

fn ranges(n: usize, value: f64) -> Vec<SourceRange> {
    (0..n)
        .map(|i| range(&format!("input-{i}"), value))
        .collect()
}

fn propose(c: &CreatureExport, r: &[SourceRange]) -> Vec<SmoothSynapseDeletion> {
    propose_smooth_synapse_deletions(c, r, &CompactionTags::default()).unwrap()
}

fn sources(p: &[SmoothSynapseDeletion]) -> Vec<&str> {
    p.iter().map(|d| d.key.from_uuid.as_str()).collect()
}

fn key(from: &str, to: &str) -> SynapseKey {
    SynapseKey {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        role: SynapseType::Standard,
    }
}

fn score(value: f64) -> CandidateScore {
    CandidateScore {
        score: value,
        out_of_sample: None,
    }
}

#[test]
fn candidates_are_ordered_by_weight_times_range_not_by_weight() {
    // A: 1e-4 * 1e-3 = 1e-7. B: 1e-5 * 1.0 = 1e-5. B has the smaller weight
    // but the larger product, so A comes first.
    let c = fan_in("LOGISTIC", &[1e-4, 1e-5]);
    let r = [range("input-0", 1e-3), range("input-1", 1.0)];
    let p = propose(&c, &r);
    assert_eq!(sources(&p), ["input-0", "input-1"]);
    assert!((p[0].product - 1e-7).abs() < 1e-18);
    assert!((p[1].product - 1e-5).abs() < 1e-16);
    assert_eq!(p[0].weight, 1e-4);
    assert_eq!(p[0].source_range, 1e-3);
    assert_eq!(p[0].key.role, SynapseType::Standard);
}

#[test]
fn equal_products_keep_the_original_synapse_order() {
    // Both products are 0.5 * 1.0 in magnitude; sign must not matter.
    let c = fan_in("LOGISTIC", &[-0.5, 0.5]);
    assert_eq!(
        sources(&propose(&c, &ranges(2, 1.0))),
        ["input-0", "input-1"]
    );
}

#[test]
fn the_skipped_weight_band_is_never_proposed() {
    assert_eq!(SKIPPED_WEIGHT_BAND_LOW, 1e-6);
    assert_eq!(SKIPPED_WEIGHT_BAND_HIGH, 3e-6);
    // Inputs 0..=3 are inside the band (1e-6, 2e-6, 3e-6 and -2e-6); 4 (9e-7)
    // and 5 (3.1e-6) sit just outside it, and 6 (0.5) is a plain control.
    let c = fan_in("LOGISTIC", &[1e-6, 2e-6, 3e-6, -2e-6, 9e-7, 3.1e-6, 0.5]);
    let proposed = propose(&c, &ranges(7, 1.0));
    let mut got = sources(&proposed).to_vec();
    got.sort_unstable();
    assert_eq!(got, ["input-4", "input-5", "input-6"]);
}

#[test]
fn a_typed_edge_is_left_alone_while_the_same_edge_untyped_is_proposed() {
    for role in ["negative", "positive", "condition"] {
        let mut c = fan_in("LOGISTIC", &[0.2, 0.3]);
        c.synapses[0].synapse_type = Some(role.to_string());
        assert_eq!(
            sources(&propose(&c, &ranges(2, 1.0))),
            ["input-1"],
            "{role}"
        );
    }
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    assert_eq!(propose(&c, &ranges(2, 1.0)).len(), 2);
}

#[test]
fn an_empty_type_string_counts_as_untyped() {
    let mut c = fan_in("LOGISTIC", &[0.2, 0.3]);
    c.synapses[0].synapse_type = Some(String::new());
    assert_eq!(propose(&c, &ranges(2, 1.0)).len(), 2);
    // Control: a real type is left alone.
    c.synapses[0].synapse_type = Some("negative".to_string());
    assert_eq!(propose(&c, &ranges(2, 1.0)).len(), 1);
}

#[test]
fn only_continuous_weighted_sum_destinations_are_candidates() {
    for squash in [
        "STEP",
        "BIPOLAR",
        "MINIMUM",
        "MAXIMUM",
        "IF",
        "TAN",
        "StdInverse",
        "Exponential",
        "LogSigmoid",
    ] {
        let c = fan_in(squash, &[0.2, 0.3]);
        assert!(propose(&c, &ranges(2, 1.0)).is_empty(), "{squash}");
    }
    for squash in ["LOGISTIC", "TANH", "IDENTITY", "ReLU"] {
        let c = fan_in(squash, &[0.2, 0.3]);
        assert_eq!(propose(&c, &ranges(2, 1.0)).len(), 2, "{squash}");
    }
}

#[test]
fn a_missing_or_unknown_destination_squash_is_not_a_candidate() {
    let mut c = fan_in("LOGISTIC", &[0.2, 0.3]);
    c.neurons[0].squash = None;
    assert!(propose(&c, &ranges(2, 1.0)).is_empty());
    c.neurons[0].squash = Some("NOT_A_SQUASH".to_string());
    assert!(propose(&c, &ranges(2, 1.0)).is_empty());
}

#[test]
fn the_last_inbound_edge_of_a_destination_is_not_proposed() {
    assert!(propose(&fan_in("LOGISTIC", &[0.2]), &ranges(1, 1.0)).is_empty());
    assert_eq!(
        propose(&fan_in("LOGISTIC", &[0.2, 0.3]), &ranges(2, 1.0)).len(),
        2
    );
}

/// Two outputs. `hidden-0` feeds `output-0`; with `extra_outward` it also
/// feeds `output-1` (untyped), which `input-1` feeds either way. Both variants
/// are valid creatures, and `extra_outward` is the only difference.
fn through_hidden(extra_outward: bool) -> CreatureExport {
    let mut synapses = vec![
        syn("input-0", "hidden-0", 0.4, None),
        syn("input-1", "hidden-0", 0.4, None),
        syn("hidden-0", OUT, 0.3, None),
        syn("input-0", OUT, 0.2, None),
        syn("input-1", "output-1", 0.25, None),
    ];
    if extra_outward {
        synapses.push(syn("hidden-0", "output-1", 0.1, None));
    }
    let mut c = creature(
        2,
        vec![
            neuron("hidden", "hidden-0", 0.1, "TANH"),
            neuron("output", OUT, 0.5, "LOGISTIC"),
            neuron("output", "output-1", 0.5, "LOGISTIC"),
        ],
        synapses,
    );
    c.output = 2;
    c
}

#[test]
fn a_hidden_source_keeps_its_last_outward_edge_while_an_input_does_not_need_one() {
    let mut r = ranges(2, 1.0);
    r.push(range("hidden-0", 1.0));
    let alone = through_hidden(false);
    assert!(neat_core::validate_creature_topology(&alone).is_ok());
    let p = propose(&alone, &r);
    // hidden-0 -> output-0 is its only outward edge: not proposed. The other
    // edges are inputs' (no outward need) into destinations with 2 inward
    // edges: input-0 -> hidden-0, input-1 -> hidden-0, input-0 -> output-0.
    assert!(!sources(&p).contains(&"hidden-0"));
    assert_eq!(p.len(), 3);
    // Control: a second outward edge makes hidden-0 -> output-0 proposable.
    let two = through_hidden(true);
    assert!(neat_core::validate_creature_topology(&two).is_ok());
    let p = propose(&two, &r);
    assert!(sources(&p).contains(&"hidden-0"));
}

#[test]
fn a_source_without_a_range_is_not_proposed() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    assert_eq!(sources(&propose(&c, &[range("input-1", 1.0)])), ["input-1"]);
    assert!(propose(&c, &[]).is_empty());
}

#[test]
fn a_range_naming_no_source_is_ignored() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    let mut r = ranges(2, 1.0);
    r.push(range("ghost", 5.0));
    assert_eq!(propose(&c, &r).len(), 2);
}

#[test]
fn an_invalid_range_names_its_source() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    for bad in [f64::NAN, -1.0, f64::INFINITY] {
        let r = [range("input-0", 1.0), range("input-1", bad)];
        match propose_smooth_synapse_deletions(&c, &r, &CompactionTags::default()) {
            Err(SmoothDeletionError::InvalidSourceRange { source_uuid, range }) => {
                assert_eq!(source_uuid, "input-1");
                assert_eq!(range.to_bits(), bad.to_bits());
            }
            other => panic!("expected InvalidSourceRange, got {other:?}"),
        }
    }
    // Control: zero is a valid (constant) source range, with product 0.
    let p = propose(&c, &[range("input-0", 0.0)]);
    assert_eq!(p[0].product, 0.0);
}

#[test]
fn a_duplicate_range_is_refused() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    let r = [range("input-0", 1.0), range("input-0", 2.0)];
    match propose_smooth_synapse_deletions(&c, &r, &CompactionTags::default()) {
        Err(SmoothDeletionError::DuplicateSourceRange { source_uuid }) => {
            assert_eq!(source_uuid, "input-0");
        }
        other => panic!("expected DuplicateSourceRange, got {other:?}"),
    }
}

#[test]
fn a_zero_input_width_is_refused_by_the_width_contract() {
    let mut c = fan_in("LOGISTIC", &[0.2, 0.3]);
    c.input = 0;
    let got = propose_smooth_synapse_deletions(&c, &[], &CompactionTags::default());
    assert!(matches!(got, Err(SmoothDeletionError::Creature(_))));
    c.input = 2;
    assert!(propose_smooth_synapse_deletions(&c, &[], &CompactionTags::default()).is_ok());
}

#[test]
fn frozen_synapses_and_frozen_destinations_are_not_proposed() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    let r = ranges(2, 1.0);
    let mut tags = CompactionTags::default();
    assert_eq!(
        propose_smooth_synapse_deletions(&c, &r, &tags)
            .unwrap()
            .len(),
        2
    );
    tags.frozen_synapses
        .insert(CompactionTags::synapse_key(&c.synapses[0]));
    let p = propose_smooth_synapse_deletions(&c, &r, &tags).unwrap();
    assert_eq!(sources(&p), ["input-1"]);
    let mut tags = CompactionTags::default();
    tags.frozen_neurons.insert(OUT.to_string());
    assert!(
        propose_smooth_synapse_deletions(&c, &r, &tags)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn zero_and_non_finite_weights_are_not_proposed() {
    // Controls are the trailing 0.5 and 0.25 edges.
    let c = fan_in(
        "LOGISTIC",
        &[
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.5,
            0.25,
        ],
    );
    let proposed = propose(&c, &ranges(7, 1.0));
    let mut got = sources(&proposed).to_vec();
    got.sort_unstable();
    assert_eq!(got, ["input-5", "input-6"]);
}

#[test]
fn deleting_removes_exactly_one_synapse_and_nothing_else() {
    let mut c = through_hidden(true);
    c.memetic = Some(MemeticExport::default());
    let mut r = ranges(2, 1.0);
    r.push(range("hidden-0", 1.0));
    let p = propose(&c, &r);
    let d = p
        .iter()
        .find(|d| d.key.from_uuid == "input-1" && d.key.to_uuid == "hidden-0")
        .unwrap();
    let out = delete_smooth_synapse(&c, d, &CompactionTags::default()).unwrap();
    // input-1 -> hidden-0 was at index 1; the rest keep their order.
    let mut expected = c.synapses.clone();
    expected.remove(1);
    assert_eq!(out.synapses, expected);
    assert_eq!(out.neurons.len(), c.neurons.len());
    for (a, b) in out.neurons.iter().zip(&c.neurons) {
        assert_eq!(a.uuid, b.uuid);
        assert_eq!(a.bias.to_bits(), b.bias.to_bits());
        assert_eq!(a.squash, b.squash);
    }
    assert!(out.memetic.is_none());
}

#[test]
fn deleting_refuses_a_key_that_matches_nothing_or_is_no_longer_eligible() {
    let c = fan_in("LOGISTIC", &[0.2, 0.3]);
    let ghost = SmoothSynapseDeletion {
        key: key("input-9", OUT),
        weight: 0.2,
        source_range: 1.0,
        product: 0.2,
    };
    assert!(delete_smooth_synapse(&c, &ghost, &CompactionTags::default()).is_none());

    let d = propose(&c, &ranges(2, 1.0)).remove(0);
    assert!(delete_smooth_synapse(&c, &d, &CompactionTags::default()).is_some());
    // Control differs only in the probed value: the destination has one inward edge.
    let single = fan_in("LOGISTIC", &[0.2]);
    assert!(delete_smooth_synapse(&single, &d, &CompactionTags::default()).is_none());
    // The creature's current weight decides, not the proposal's: now in the band.
    let mut banded = c.clone();
    banded.synapses[0].weight = 2e-6;
    assert!(delete_smooth_synapse(&banded, &d, &CompactionTags::default()).is_none());
}

#[test]
fn a_deleted_edge_from_a_zero_source_leaves_the_output_unchanged() {
    // With input-0 = 0 its edge contributes 0 * 0.7 = 0 to the pre-activation,
    // so deleting it must not move the output: the bias stays in place.
    let c = fan_in("IDENTITY", &[0.7, 0.3]);
    let d = propose(&c, &ranges(2, 1.0))
        .into_iter()
        .find(|d| d.key.from_uuid == "input-0")
        .unwrap();
    let trial = delete_smooth_synapse(&c, &d, &CompactionTags::default()).unwrap();
    let record = [0.0_f32, 2.0];
    let parent = compile_creature(&c).unwrap().activate(&record, 1)[0];
    let child = compile_creature(&trial).unwrap().activate(&record, 1)[0];
    // 0.5 bias + 0.3 * 2.0 = 1.1 on both sides.
    assert!((parent - 1.1).abs() < 1e-6);
    assert_eq!(parent, child);
}

// ---------------------------------------------------------------- driver

type Scorer<'a> = Box<dyn FnMut(&CreatureExport) -> Result<CandidateScore, String> + 'a>;

fn never() -> bool {
    false
}

#[test]
fn every_trial_is_the_current_creature_minus_exactly_one_synapse() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2, 0.3, 0.4]);
    let mut seen: Vec<(usize, usize)> = Vec::new();
    // Accept every trial: each strictly beats the last (fewer synapses = higher).
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(4, 1.0),
        &mut CompactionTags::default(),
        |t: &CreatureExport| {
            seen.push((t.synapses.len(), t.neurons.len()));
            Ok::<_, String>(score(-(t.synapses.len() as f64)))
        },
        never,
    )
    .unwrap();
    // Baseline has 4; then 3, 2, 1 (each trial removes one from the current).
    // The fourth candidate is skipped: its destination would be left with none.
    assert_eq!(seen, [(4, 1), (3, 1), (2, 1), (1, 1)]);
    assert_eq!(report.candidate_scores, 3);
    assert_eq!(report.candidates, 4);
    assert_eq!(report.creature.synapses.len(), 1);
    assert_eq!(report.outcome, CompactOutcome::Changed);
}

#[test]
fn a_rejection_of_a_larger_product_does_not_drop_a_smaller_one() {
    // Products ascending: input-0 (0.1), input-1 (0.2), input-2 (0.3), input-3 (0.4).
    // The scorer rejects deleting input-1 but accepts input-0 and input-2.
    let c = fan_in("LOGISTIC", &[0.1, 0.2, 0.3, 0.4]);
    let has = |t: &CreatureExport, from: &str| t.synapses.iter().any(|s| s.from_uuid == from);
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(4, 1.0),
        &mut CompactionTags::default(),
        |t: &CreatureExport| {
            let value = if !has(t, "input-1") {
                -10.0
            } else {
                -(t.synapses.len() as f64)
            };
            Ok::<_, String>(score(value))
        },
        never,
    )
    .unwrap();
    // Baseline -4. input-0 gone: -3 accepted. input-1 gone: -10 rejected.
    // input-2 gone (input-1 kept): -2 accepted. input-3 gone leaves only
    // input-1: -1 accepted too.
    let accepted: Vec<&str> = report
        .accepted
        .iter()
        .map(|k| k.from_uuid.as_str())
        .collect();
    assert_eq!(accepted, ["input-0", "input-2", "input-3"]);
    assert_eq!(report.creature.synapses.len(), 1);
    assert!(has(&report.creature, "input-1"));
    assert_eq!(report.candidate_scores, 4);
}

#[test]
fn an_equal_score_is_rejected() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2]);
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut CompactionTags::default(),
        |_: &CreatureExport| Ok::<_, String>(score(1.0)),
        never,
    )
    .unwrap();
    assert!(report.accepted.is_empty());
    assert_eq!(report.candidate_scores, 2);
    // Control: a strictly higher score for the first trial is accepted.
    let mut first = true;
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut CompactionTags::default(),
        |t: &CreatureExport| {
            let v = if t.synapses.len() < 2 && first {
                first = false;
                1.5
            } else {
                1.0
            };
            Ok::<_, String>(score(v))
        },
        never,
    )
    .unwrap();
    assert_eq!(report.accepted.len(), 1);
}

#[test]
fn a_worse_held_out_score_rejects_a_better_in_sample_score() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2]);
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut CompactionTags::default(),
        |t: &CreatureExport| {
            let shrunk = t.synapses.len() < 2;
            Ok::<_, String>(CandidateScore {
                score: if shrunk { 2.0 } else { 1.0 },
                out_of_sample: Some(if shrunk { 0.4 } else { 0.5 }),
            })
        },
        never,
    )
    .unwrap();
    assert!(report.accepted.is_empty());
}

#[test]
fn nothing_accepted_returns_the_input_unchanged_with_its_memetic_record() {
    let mut c = fan_in("LOGISTIC", &[0.1, 0.2]);
    c.memetic = Some(MemeticExport::default());
    let mut tags = CompactionTags::default();
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut tags,
        |t: &CreatureExport| Ok::<_, String>(score(t.synapses.len() as f64)),
        never,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::NoOp);
    assert_eq!(report.creature, c);
    assert_eq!(report.best, report.baseline);
    assert_eq!(report.baseline, score(2.0));
}

#[test]
fn a_changed_result_drops_the_memetic_record_and_narrows_the_tags() {
    let mut c = fan_in("LOGISTIC", &[0.1, 0.2]);
    c.memetic = Some(MemeticExport::default());
    let mut tags = CompactionTags::default();
    tags.frozen_synapses.insert((
        "input-0".to_string(),
        OUT.to_string(),
        Some("negative".to_string()),
    ));
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut tags,
        |t: &CreatureExport| Ok::<_, String>(score(-(t.synapses.len() as f64))),
        never,
    )
    .unwrap();
    assert_eq!(report.outcome, CompactOutcome::Changed);
    assert!(report.creature.memetic.is_none());
    // The tag named a synapse the result does not contain, so it is retired.
    assert!(tags.frozen_synapses.is_empty());
}

#[test]
fn an_expired_deadline_refuses_and_leaves_the_tags_alone() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2, 0.3]);
    let mut tags = CompactionTags::default();
    tags.frozen_neurons.insert("ghost".to_string());
    let before = tags.clone();
    // Expires on the third poll: baseline and one trial are scored first.
    let mut polls = 0;
    let got = score_smooth_synapse_deletions(
        &c,
        &ranges(3, 1.0),
        &mut tags,
        |t: &CreatureExport| Ok::<_, String>(score(-(t.synapses.len() as f64))),
        || {
            polls += 1;
            polls > 2
        },
    );
    match got {
        Err(SmoothDeletionScoreError::Score(ScoreVerifiedError::Compact(
            CompactError::DeadlineExceeded { steps_completed },
        ))) => assert_eq!(steps_completed, 1),
        other => panic!("expected DeadlineExceeded, got {other:?}"),
    }
    assert_eq!(tags, before);
}

#[test]
fn scorer_failures_and_nan_scores_are_reported() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2]);
    let mut tags = CompactionTags::default();
    let got = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut tags,
        |t: &CreatureExport| {
            if t.synapses.len() < 2 {
                Err("boom".to_string())
            } else {
                Ok(score(0.0))
            }
        },
        never,
    );
    assert!(matches!(
        got,
        Err(SmoothDeletionScoreError::Score(ScoreVerifiedError::Scorer(ref m))) if m == "boom"
    ));
    let mut scorer: Scorer =
        Box::new(|t| Ok(score(if t.synapses.len() < 2 { f64::NAN } else { 0.0 })));
    let got = score_smooth_synapse_deletions(&c, &ranges(2, 1.0), &mut tags, &mut *scorer, never);
    assert!(matches!(
        got,
        Err(SmoothDeletionScoreError::Score(ScoreVerifiedError::NonFiniteScore { score })) if score.is_nan()
    ));
}

#[test]
fn a_bad_range_is_reported_as_a_proposal_error() {
    let c = fan_in("LOGISTIC", &[0.1, 0.2]);
    let got = score_smooth_synapse_deletions(
        &c,
        &[range("input-0", f64::NAN)],
        &mut CompactionTags::default(),
        |_: &CreatureExport| Ok::<_, String>(score(0.0)),
        never,
    );
    assert!(matches!(
        got,
        Err(SmoothDeletionScoreError::Proposal(
            SmoothDeletionError::InvalidSourceRange { .. }
        ))
    ));
}

#[test]
fn a_candidate_whose_destination_was_left_with_one_inward_edge_is_skipped_unscored() {
    // Two inward edges: accepting the first leaves one, so the second is
    // skipped without a score. Only the baseline and one trial are scored.
    let c = fan_in("LOGISTIC", &[0.1, 0.2]);
    let mut calls = 0;
    let report = score_smooth_synapse_deletions(
        &c,
        &ranges(2, 1.0),
        &mut CompactionTags::default(),
        |t: &CreatureExport| {
            calls += 1;
            Ok::<_, String>(score(-(t.synapses.len() as f64)))
        },
        never,
    )
    .unwrap();
    assert_eq!(report.candidates, 2);
    assert_eq!(report.candidate_scores, 1);
    assert_eq!(calls, 2);
    assert_eq!(report.creature.synapses.len(), 1);
}
