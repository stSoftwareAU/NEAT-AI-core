//! Frozen neurons and synapses are topology-fixed (Issue #964).
//!
//! Every expected value is a literal worked out by hand from the fixture. Each
//! refusal test shows the same input with only the frozen mark removed is
//! accepted or rewritten, so the mark is what holds the structure.

use neat_core::compact_tags::CompactionTags;
use neat_core::squash_trial::{SquashTrialError, squash_trial};
use neat_core::{
    CompactMode, CompactOptions, CompactOutcome, CreatureExport, FrozenRefitError,
    FrozenTopologyError, NeuronExport, PruneError, SynapseExport, SynapseKey, SynapseType,
    check_frozen_topology, compact_creature, compact_creature_json, has_frozen, prune_neuron,
    prune_synapse, refit_frozen_synapse,
};
use serde_json::{Value, json};

fn neuron(uuid: &str, kind: &str, squash: &str, frozen: Option<bool>) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.into(),
        uuid: uuid.into(),
        bias: 0.0,
        squash: Some(squash.into()),
        tags: None,
        frozen,
    }
}

fn synapse(from: &str, to: &str, weight: f64, frozen: Option<bool>) -> SynapseExport {
    SynapseExport {
        from_uuid: from.into(),
        to_uuid: to.into(),
        weight,
        synapse_type: None,
        frozen,
    }
}

fn creature(
    inputs: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input: inputs,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

/// input-0 -> h (COMPLEMENT) -> output-0; the bypass removes `h` when it is free.
fn complement_chain(h_frozen: Option<bool>) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("h", "hidden", "COMPLEMENT", h_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "h", 1.0, None),
            synapse("h", "output-0", 1.0, None),
        ],
    )
}

/// A hidden ReLU `h` fed by a zero-weight synapse from input-0 and feeding the
/// output; input-1 feeds the output directly.
fn zero_weight_into_h(h_frozen: Option<bool>) -> CreatureExport {
    creature(
        2,
        vec![
            neuron("h", "hidden", "ReLU", h_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "h", 0.0, None),
            synapse("h", "output-0", 1.0, None),
            synapse("input-1", "output-0", 1.0, None),
        ],
    )
}

fn has_neuron(c: &CreatureExport, uuid: &str) -> bool {
    c.neurons.iter().any(|n| n.uuid == uuid)
}

fn has_synapse(c: &CreatureExport, from: &str, to: &str) -> bool {
    c.synapses
        .iter()
        .any(|s| s.from_uuid == from && s.to_uuid == to)
}

// ---- check_frozen_topology -------------------------------------------------

#[test]
fn an_identical_creature_honours_its_frozen_marks() {
    let c = complement_chain(Some(true));
    assert_eq!(check_frozen_topology(&c, &c.clone()), Ok(()));
    assert!(has_frozen(&c));
    assert!(!has_frozen(&complement_chain(None)));
}

#[test]
fn removing_a_frozen_neuron_is_refused_but_an_unfrozen_one_may_go() {
    let before = complement_chain(Some(true));
    let mut after = before.clone();
    after.neurons.retain(|n| n.uuid != "h");
    after.synapses.clear();
    assert_eq!(
        check_frozen_topology(&before, &after),
        Err(FrozenTopologyError::NeuronRemoved { uuid: "h".into() })
    );
    let control = complement_chain(None);
    assert_eq!(check_frozen_topology(&control, &after), Ok(()));
}

#[test]
fn changing_a_frozen_neurons_squash_or_type_is_refused() {
    let before = complement_chain(Some(true));
    let mut squash = before.clone();
    squash.neurons[0].squash = Some("ReLU".into());
    assert_eq!(
        check_frozen_topology(&before, &squash),
        Err(FrozenTopologyError::NeuronChanged { uuid: "h".into() })
    );
    let mut kind = before.clone();
    kind.neurons[0].neuron_type = "output".into();
    assert_eq!(
        check_frozen_topology(&before, &kind),
        Err(FrozenTopologyError::NeuronChanged { uuid: "h".into() })
    );
    let control = complement_chain(None);
    assert_eq!(check_frozen_topology(&control, &squash), Ok(()));
}

#[test]
fn a_dropped_frozen_mark_is_refused() {
    let before = complement_chain(Some(true));
    let mut after = before.clone();
    after.neurons[0].frozen = None;
    assert_eq!(
        check_frozen_topology(&before, &after),
        Err(FrozenTopologyError::MarkDropped { uuid: "h".into() })
    );
}

#[test]
fn adding_or_removing_a_synapse_touching_a_frozen_neuron_is_refused() {
    let before = complement_chain(Some(true));
    let mut added = before.clone();
    added
        .synapses
        .push(synapse("input-0", "output-0", 0.5, None));
    // The new edge touches neither end of `h`, so it is allowed.
    assert_eq!(check_frozen_topology(&before, &added), Ok(()));
    added.synapses.push(synapse("h", "h", 0.5, None));
    assert_eq!(
        check_frozen_topology(&before, &added),
        Err(FrozenTopologyError::SynapseAdded {
            from_uuid: "h".into(),
            to_uuid: "h".into(),
            role: None,
        })
    );
    let mut removed = before.clone();
    removed.synapses.remove(1);
    assert_eq!(
        check_frozen_topology(&before, &removed),
        Err(FrozenTopologyError::SynapseRemoved {
            from_uuid: "h".into(),
            to_uuid: "output-0".into(),
            role: None,
        })
    );
    let control = complement_chain(None);
    assert_eq!(check_frozen_topology(&control, &removed), Ok(()));
}

#[test]
fn a_frozen_synapse_keeps_its_weight_bit_for_bit_and_its_mark() {
    let mut before = complement_chain(None);
    before.synapses[0].frozen = Some(true);
    let mut weight = before.clone();
    weight.synapses[0].weight = 1.0000000000000002;
    assert_eq!(
        check_frozen_topology(&before, &weight),
        Err(FrozenTopologyError::WeightChanged {
            from_uuid: "input-0".into(),
            to_uuid: "h".into(),
            role: None,
            before: 1.0,
            after: 1.0000000000000002,
        })
    );
    let mut dropped = before.clone();
    dropped.synapses[0].frozen = Some(false);
    assert_eq!(
        check_frozen_topology(&before, &dropped),
        Err(FrozenTopologyError::SynapseMarkDropped {
            from_uuid: "input-0".into(),
            to_uuid: "h".into(),
            role: None,
        })
    );
    let mut gone = before.clone();
    gone.synapses.remove(0);
    assert_eq!(
        check_frozen_topology(&before, &gone),
        Err(FrozenTopologyError::SynapseRemoved {
            from_uuid: "input-0".into(),
            to_uuid: "h".into(),
            role: None,
        })
    );
    let mut control = weight.clone();
    control.synapses[0].frozen = None;
    let mut unfrozen_before = before.clone();
    unfrozen_before.synapses[0].frozen = None;
    assert_eq!(check_frozen_topology(&unfrozen_before, &control), Ok(()));
}

#[test]
fn a_frozen_zero_and_a_frozen_negative_zero_are_different_weights() {
    let mut before = complement_chain(None);
    before.synapses[0].weight = 0.0;
    before.synapses[0].frozen = Some(true);
    let mut after = before.clone();
    after.synapses[0].weight = -0.0;
    assert!(matches!(
        check_frozen_topology(&before, &after),
        Err(FrozenTopologyError::WeightChanged { .. })
    ));
}

#[test]
fn one_surviving_row_cannot_answer_for_two_frozen_synapses() {
    // Two identical frozen +0.0 rows input-0 -> output-0. A result keeping a
    // single row has lost one frozen synapse, whichever row it kept.
    let before = creature(
        2,
        vec![neuron("output-0", "output", "IDENTITY", None)],
        vec![
            synapse("input-0", "output-0", 0.0, Some(true)),
            synapse("input-0", "output-0", 0.0, Some(true)),
            synapse("input-1", "output-0", 1.0, None),
        ],
    );
    let mut after = before.clone();
    after.synapses.remove(1);
    assert!(matches!(
        check_frozen_topology(&before, &after),
        Err(FrozenTopologyError::SynapseRemoved { .. })
    ));
    // Control: keeping both rows is accepted.
    assert_eq!(check_frozen_topology(&before, &before), Ok(()));
    // Control: a frozen row plus an unfrozen duplicate coalescing into the
    // frozen survivor loses nothing frozen.
    let mut mixed = before.clone();
    mixed.synapses[1].frozen = None;
    let mut merged = mixed.clone();
    merged.synapses.remove(1);
    assert_eq!(check_frozen_topology(&mixed, &merged), Ok(()));
}

#[test]
fn errors_name_the_offending_structure() {
    let e = FrozenTopologyError::NeuronRemoved { uuid: "h".into() };
    assert_eq!(e.to_string(), "frozen neuron h was removed");
}

// ---- refit_frozen_synapse --------------------------------------------------

fn refit_fixture() -> CreatureExport {
    let mut c = complement_chain(None);
    c.synapses[0].frozen = Some(true);
    c
}

#[test]
fn a_refit_changes_only_the_one_weight() {
    let mut c = refit_fixture();
    refit_frozen_synapse(&mut c, "input-0", "h", None, 0.25).expect("refit succeeds");
    let mut expected = refit_fixture();
    expected.synapses[0].weight = 0.25;
    assert_eq!(c, expected);
    assert_eq!(c.synapses[0].frozen, Some(true));
}

#[test]
fn a_refit_refuses_a_weight_that_is_not_finite_as_f32() {
    for weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e39] {
        let mut c = refit_fixture();
        let err = refit_frozen_synapse(&mut c, "input-0", "h", None, weight).unwrap_err();
        assert!(
            matches!(err, FrozenRefitError::NonFinite { .. }),
            "{weight}"
        );
        assert_eq!(c, refit_fixture(), "creature unchanged for {weight}");
    }
}

#[test]
fn a_refit_refuses_a_missing_unfrozen_or_ambiguous_target() {
    let mut c = refit_fixture();
    assert_eq!(
        refit_frozen_synapse(&mut c, "input-0", "nowhere", None, 1.0),
        Err(FrozenRefitError::NotFound)
    );
    assert_eq!(
        refit_frozen_synapse(&mut c, "h", "output-0", None, 1.0),
        Err(FrozenRefitError::NotFrozen)
    );
    assert_eq!(
        refit_frozen_synapse(&mut c, "input-0", "h", Some("positive"), 1.0),
        Err(FrozenRefitError::NotFound)
    );
    c.synapses.push(synapse("input-0", "h", 2.0, Some(true)));
    let before = c.clone();
    assert_eq!(
        refit_frozen_synapse(&mut c, "input-0", "h", None, 1.0),
        Err(FrozenRefitError::Ambiguous { count: 2 })
    );
    assert_eq!(c, before);
}

// ---- compact_creature ------------------------------------------------------

#[test]
fn compaction_removes_an_unfrozen_complement_neuron_but_keeps_a_frozen_one() {
    let free = compact_creature(&complement_chain(None), &CompactOptions::default()).unwrap();
    assert_eq!(free.outcome, CompactOutcome::Changed);
    assert!(!has_neuron(&free.creature, "h"), "control: h is bypassed");

    let input = complement_chain(Some(true));
    let kept = compact_creature(&input, &CompactOptions::default()).unwrap();
    assert!(has_neuron(&kept.creature, "h"));
    let h = kept
        .creature
        .neurons
        .iter()
        .find(|n| n.uuid == "h")
        .unwrap();
    assert_eq!(h.squash.as_deref(), Some("COMPLEMENT"));
    assert_eq!(h.frozen, Some(true));
    assert!(has_synapse(&kept.creature, "input-0", "h"));
    assert!(has_synapse(&kept.creature, "h", "output-0"));
    assert_eq!(check_frozen_topology(&input, &kept.creature), Ok(()));
}

#[test]
fn compaction_keeps_a_zero_weight_synapse_touching_a_frozen_neuron() {
    let free = compact_creature(&zero_weight_into_h(None), &CompactOptions::default()).unwrap();
    assert!(
        !has_synapse(&free.creature, "input-0", "h"),
        "control: the zero-weight synapse is pruned"
    );

    let input = zero_weight_into_h(Some(true));
    let kept = compact_creature(&input, &CompactOptions::default()).unwrap();
    assert!(has_neuron(&kept.creature, "h"));
    let row = kept
        .creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == "input-0" && s.to_uuid == "h")
        .expect("the zero-weight synapse survives");
    assert_eq!(row.weight, 0.0);
    assert_eq!(check_frozen_topology(&input, &kept.creature), Ok(()));
}

#[test]
fn compaction_keeps_a_frozen_synapse_whose_weight_is_exactly_zero() {
    let build = |frozen| {
        creature(
            2,
            vec![neuron("output-0", "output", "IDENTITY", None)],
            vec![
                synapse("input-0", "output-0", 0.0, frozen),
                synapse("input-1", "output-0", 1.0, None),
            ],
        )
    };
    let free = compact_creature(&build(None), &CompactOptions::default()).unwrap();
    assert!(
        !has_synapse(&free.creature, "input-0", "output-0"),
        "control: the unfrozen zero weight is pruned"
    );
    let kept = compact_creature(&build(Some(true)), &CompactOptions::default()).unwrap();
    let row = kept
        .creature
        .synapses
        .iter()
        .find(|s| s.from_uuid == "input-0")
        .expect("frozen zero weight survives");
    assert_eq!(row.weight.to_bits(), 0.0f64.to_bits());
    assert_eq!(row.frozen, Some(true));
}

#[test]
fn aggressive_compaction_leaves_frozen_synapses_alone() {
    let build = |frozen| {
        creature(
            2,
            vec![neuron("output-0", "output", "IDENTITY", None)],
            vec![
                synapse("input-0", "output-0", 1e-9, frozen),
                synapse("input-1", "output-0", 1.0, None),
            ],
        )
    };
    let options = CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: 0.01,
            frozen_synapses: vec![],
        },
        ..CompactOptions::default()
    };
    let free = compact_creature(&build(None), &options).unwrap();
    assert!(!has_synapse(&free.creature, "input-0", "output-0"));
    let kept = compact_creature(&build(Some(true)), &options).unwrap();
    assert!(has_synapse(&kept.creature, "input-0", "output-0"));
}

/// Two COMPLEMENT neurons in series; each is bypassed when it is free. The
/// tiny `input-1` synapse is dropped by an aggressive prune whatever the
/// neurons do, so the run is `Changed` even when both are held (marks are
/// written back onto a changed result only).
fn two_complement_chain(a_frozen: Option<bool>, b_frozen: Option<bool>) -> CreatureExport {
    creature(
        2,
        vec![
            neuron("a", "hidden", "COMPLEMENT", a_frozen),
            neuron("b", "hidden", "COMPLEMENT", b_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("a", "b", 1.0, None),
            synapse("b", "output-0", 1.0, None),
            synapse("input-1", "output-0", 1e-9, None),
        ],
    )
}

fn mark_of(c: &CreatureExport, uuid: &str) -> Option<bool> {
    c.neurons.iter().find(|n| n.uuid == uuid).unwrap().frozen
}

#[test]
fn caller_frozen_tags_and_struct_marks_form_one_contract() {
    let aggressive = CompactOptions {
        mode: CompactMode::Aggressive {
            weight_threshold: 0.01,
            frozen_synapses: vec![],
        },
        ..CompactOptions::default()
    };
    // Control: with nothing frozen both neurons are bypassed.
    let mut free_tags = CompactionTags::default();
    let free = neat_core::compact_creature_with_tags_until(
        &two_complement_chain(None, None),
        &aggressive,
        None,
        &mut free_tags,
        || false,
    )
    .unwrap();
    assert!(!has_neuron(&free.creature, "a"));
    assert!(!has_neuron(&free.creature, "b"));

    // `a` is frozen by its struct mark only; `b` by the caller's tag only.
    let mut tags = CompactionTags::default();
    tags.frozen_neurons.insert("b".into());
    let result = neat_core::compact_creature_with_tags_until(
        &two_complement_chain(Some(true), None),
        &aggressive,
        None,
        &mut tags,
        || false,
    )
    .unwrap();
    assert_eq!(result.outcome, CompactOutcome::Changed);
    assert!(!has_synapse(&result.creature, "input-1", "output-0"));
    assert!(has_neuron(&result.creature, "a"));
    assert!(has_neuron(&result.creature, "b"));
    assert_eq!(mark_of(&result.creature, "a"), Some(true));
    assert_eq!(mark_of(&result.creature, "b"), Some(true));
    assert!(tags.frozen_neurons.contains("a"));
    assert!(tags.frozen_neurons.contains("b"));
    assert_eq!(tags.frozen_neurons.len(), 2);
}

/// input-0 feeds `d`, which has no outward synapse; input-0 also feeds the output.
fn dead_end_hidden(d_frozen: Option<bool>) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("d", "hidden", "ReLU", d_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "d", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn post_prune_cleanup_keeps_a_frozen_dead_end_neuron() {
    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        ..CompactOptions::default()
    };
    let free = compact_creature(&dead_end_hidden(None), &options).unwrap();
    assert_eq!(free.outcome, CompactOutcome::Changed);
    assert!(!has_neuron(&free.creature, "d"), "control: d is removed");
    assert!(!has_synapse(&free.creature, "input-0", "d"));

    let kept = compact_creature(&dead_end_hidden(Some(true)), &options).unwrap();
    assert!(has_neuron(&kept.creature, "d"));
    assert_eq!(mark_of(&kept.creature, "d"), Some(true));
    assert!(has_synapse(&kept.creature, "input-0", "d"));
    assert!(has_synapse(&kept.creature, "input-0", "output-0"));
}

/// Two identical rows from a constant into a MINIMUM output, plus an unfrozen
/// input row. At a MINIMUM target cleanup coalesces rows that share a key
/// exactly when the source is a constant, to the extreme of the two weights, so
/// two equal rows become one row of the same weight.
fn duplicate_constant_rows(frozen: Option<bool>) -> CreatureExport {
    let mut constant = neuron("c", "constant", "IDENTITY", None);
    constant.bias = 1.0;
    creature(
        1,
        vec![constant, neuron("output-0", "output", "MINIMUM", None)],
        vec![
            synapse("c", "output-0", 0.5, frozen),
            synapse("c", "output-0", 0.5, frozen),
            synapse("input-0", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn post_prune_cleanup_never_coalesces_two_frozen_synapses_into_one() {
    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        ..CompactOptions::default()
    };
    let rows_from_c = |c: &CreatureExport| c.synapses.iter().filter(|s| s.from_uuid == "c").count();
    // Control: unfrozen duplicates are ordinary cleanup and merge into one row.
    let free = compact_creature(&duplicate_constant_rows(None), &options).unwrap();
    assert_eq!(rows_from_c(&free.creature), 1, "control: duplicates merge");

    let before = duplicate_constant_rows(Some(true));
    let kept = compact_creature(&before, &options).unwrap();
    assert_eq!(rows_from_c(&kept.creature), 2);
    assert_eq!(check_frozen_topology(&before, &kept.creature), Ok(()));
}

#[test]
fn variants_keep_a_frozen_neuron_in_the_safe_and_aggressive_reports() {
    let run = |c: &CreatureExport| {
        neat_core::compact_creature_variants_until(
            c,
            false,
            0.01,
            &[],
            None,
            &CompactionTags::default(),
            || false,
        )
        .unwrap()
    };
    let free = run(&complement_chain(None));
    assert!(!has_neuron(&free.safe.creature, "h"), "control: safe");
    let free_aggressive = free.aggressive.expect("aggressive report");
    assert!(
        !has_neuron(&free_aggressive.creature, "h"),
        "control: aggressive"
    );

    let kept = run(&complement_chain(Some(true)));
    assert!(has_neuron(&kept.safe.creature, "h"));
    assert_eq!(mark_of(&kept.safe.creature, "h"), Some(true));
    let aggressive = kept.aggressive.expect("aggressive report");
    assert!(has_neuron(&aggressive.creature, "h"));
    assert_eq!(mark_of(&aggressive.creature, "h"), Some(true));
}

// ---- compact_creature_json -------------------------------------------------

fn compact_json(creature: &CreatureExport) -> Value {
    let request = json!({ "creature": serde_json::to_value(creature).unwrap() });
    serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
}

#[test]
fn the_json_round_trip_keeps_a_frozen_neuron_and_leaves_absent_marks_absent() {
    let answer = compact_json(&complement_chain(Some(true)));
    assert_eq!(answer["ok"], true, "{answer}");
    let neurons = answer["creature"]["neurons"].as_array().unwrap();
    let h = neurons.iter().find(|n| n["uuid"] == "h").expect("h kept");
    assert_eq!(h["frozen"], true);
    let out = neurons.iter().find(|n| n["uuid"] == "output-0").unwrap();
    assert!(out.get("frozen").is_none(), "an absent mark stays absent");

    let free = compact_json(&complement_chain(None));
    let neurons = free["creature"]["neurons"].as_array().unwrap();
    assert!(neurons.iter().all(|n| n.get("frozen").is_none()));
    assert!(neurons.iter().all(|n| n["uuid"] != "h"));
}

// ---- prune -----------------------------------------------------------------

fn prunable(frozen: Option<bool>) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("h-1", "hidden", "ReLU", frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "h-1", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
            synapse("h-1", "output-0", 0.2, None),
        ],
    )
}

#[test]
fn pruning_a_frozen_neuron_is_refused_and_the_unfrozen_control_succeeds() {
    assert!(prune_neuron(&prunable(None), "h-1", None).is_ok());
    match prune_neuron(&prunable(Some(true)), "h-1", None) {
        Err(PruneError::Frozen { uuid }) => assert_eq!(uuid, "h-1"),
        other => panic!("expected Frozen, got {other:?}"),
    }
}

#[test]
fn pruning_a_neuron_joined_to_a_frozen_neuron_is_refused() {
    let mut c = creature(
        1,
        vec![
            neuron("a", "hidden", "ReLU", None),
            neuron("b", "hidden", "ReLU", Some(true)),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("a", "b", 1.0, None),
            synapse("b", "output-0", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    );
    match prune_neuron(&c, "a", None) {
        Err(PruneError::Frozen { uuid }) => assert_eq!(uuid, "b"),
        other => panic!("expected Frozen, got {other:?}"),
    }
    c.neurons[1].frozen = None;
    assert!(prune_neuron(&c, "a", None).is_ok());
}

#[test]
fn pruning_a_frozen_synapse_is_refused_and_the_unfrozen_control_succeeds() {
    let key = SynapseKey {
        from_uuid: "h-1".into(),
        to_uuid: "output-0".into(),
        role: SynapseType::Standard,
    };
    assert!(prune_synapse(&prunable(None), &key, None).is_ok());
    let mut c = prunable(None);
    c.synapses[2].frozen = Some(true);
    assert!(matches!(
        prune_synapse(&c, &key, None),
        Err(PruneError::FrozenSynapse { .. })
    ));
    assert!(matches!(
        prune_synapse(&prunable(Some(true)), &key, None),
        Err(PruneError::FrozenSynapse { .. })
    ));
}

// ---- squash_trial ----------------------------------------------------------

#[test]
fn a_struct_marked_frozen_neuron_refuses_a_squash_trial() {
    let free = squash_trial(
        &complement_chain(None),
        "h",
        "ReLU",
        &CompactionTags::default(),
    );
    assert!(
        free.is_ok(),
        "control: the unmarked neuron may change squash"
    );
    match squash_trial(
        &complement_chain(Some(true)),
        "h",
        "ReLU",
        &CompactionTags::default(),
    ) {
        Err(SquashTrialError::Frozen { uuid }) => assert_eq!(uuid, "h"),
        other => panic!("expected Frozen, got {other:?}"),
    }
}

// ---- a frozen neighbourhood holds back only its own rewrites ---------------

/// Frozen ReLU `h` fed by a zero-weight synapse from input-0; an unrelated
/// COMPLEMENT pass-through `c` on input-1; and an unrelated ReLU `g` with a
/// zero-weight synapse from input-1. Listed `c` first so the bypass, the
/// zero-weight prune and the frozen synapse all meet in one safe pass.
fn frozen_beside_unrelated_rewrites(h_frozen: Option<bool>) -> CreatureExport {
    creature(
        2,
        vec![
            neuron("c", "hidden", "COMPLEMENT", None),
            neuron("g", "hidden", "ReLU", None),
            neuron("h", "hidden", "ReLU", h_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-1", "c", 1.0, None),
            synapse("c", "output-0", 1.0, None),
            synapse("input-0", "g", 1.0, None),
            synapse("input-1", "g", 0.0, None),
            synapse("g", "output-0", 1.0, None),
            synapse("input-0", "h", 0.0, None),
            synapse("input-0", "h", 0.5, None),
            synapse("h", "output-0", 1.0, None),
        ],
    )
}

/// The rewrites unrelated to `h` happened: `c` bypassed, the zero-weight
/// `input-1 -> g` pruned. The frozen neighbourhood is untouched.
fn assert_unrelated_rewrites_ran_and_h_held(input: &CreatureExport, out: &CreatureExport) {
    assert!(
        !has_neuron(out, "c"),
        "the unrelated COMPLEMENT is bypassed"
    );
    assert!(
        !out.synapses
            .iter()
            .any(|s| s.from_uuid == "input-1" && s.to_uuid == "g"),
        "the unrelated zero-weight synapse is pruned"
    );
    assert!(has_neuron(out, "h"));
    assert_eq!(mark_of(out, "h"), Some(true));
    let into_h: Vec<f64> = out
        .synapses
        .iter()
        .filter(|s| s.from_uuid == "input-0" && s.to_uuid == "h")
        .map(|s| s.weight)
        .collect();
    assert_eq!(into_h, vec![0.0, 0.5], "both synapses into h are kept");
    assert_eq!(check_frozen_topology(input, out), Ok(()));
}

#[test]
fn a_frozen_neuron_does_not_hold_back_unrelated_safe_rewrites() {
    let free = compact_creature(
        &frozen_beside_unrelated_rewrites(None),
        &CompactOptions::default(),
    )
    .unwrap();
    assert!(
        !free
            .creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == "input-0" && s.to_uuid == "h" && s.weight == 0.0),
        "control: unfrozen, the zero-weight synapse into h is pruned too"
    );

    let input = frozen_beside_unrelated_rewrites(Some(true));
    let kept = compact_creature(&input, &CompactOptions::default()).unwrap();
    assert_unrelated_rewrites_ran_and_h_held(&input, &kept.creature);

    let aggressive = compact_creature(
        &input,
        &CompactOptions {
            mode: CompactMode::Aggressive {
                weight_threshold: 0.01,
                frozen_synapses: Vec::new(),
            },
            ..CompactOptions::default()
        },
    )
    .unwrap();
    assert_unrelated_rewrites_ran_and_h_held(&input, &aggressive.creature);
}

#[test]
fn a_frozen_neuron_does_not_hold_back_unrelated_rewrites_through_json() {
    let input = frozen_beside_unrelated_rewrites(Some(true));
    let answer = compact_json(&input);
    assert_eq!(answer["ok"], true, "{answer}");
    let out: CreatureExport = serde_json::from_value(answer["creature"].clone()).unwrap();
    assert_unrelated_rewrites_ran_and_h_held(&input, &out);
}

#[test]
fn a_frozen_neuron_does_not_hold_back_unrelated_rewrites_in_variants() {
    let input = frozen_beside_unrelated_rewrites(Some(true));
    let variants = neat_core::compact_creature_variants_until(
        &input,
        false,
        0.01,
        &[],
        None,
        &CompactionTags::default(),
        || false,
    )
    .unwrap();
    assert_unrelated_rewrites_ran_and_h_held(&input, &variants.safe.creature);
    let aggressive = variants.aggressive.expect("aggressive report");
    assert_unrelated_rewrites_ran_and_h_held(&input, &aggressive.creature);
}

/// `a` is a COMPLEMENT feeding frozen `h`; `b` is an unrelated COMPLEMENT
/// listed after it. A bypass of `a` would rewire synapses into `h`.
fn complement_beside_frozen_then_free(h_frozen: Option<bool>) -> CreatureExport {
    creature(
        2,
        vec![
            neuron("a", "hidden", "COMPLEMENT", None),
            neuron("h", "hidden", "ReLU", h_frozen),
            neuron("b", "hidden", "COMPLEMENT", None),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "a", 1.0, None),
            synapse("a", "h", 1.0, None),
            synapse("h", "output-0", 1.0, None),
            synapse("input-1", "b", 1.0, None),
            synapse("b", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn a_complement_beside_a_frozen_neuron_is_passed_over_and_the_next_is_bypassed() {
    let free = compact_creature(
        &complement_beside_frozen_then_free(None),
        &CompactOptions::default(),
    )
    .unwrap();
    assert!(!has_neuron(&free.creature, "a"), "control: a is bypassed");
    assert!(!has_neuron(&free.creature, "b"), "control: b is bypassed");

    let input = complement_beside_frozen_then_free(Some(true));
    let kept = compact_creature(&input, &CompactOptions::default()).unwrap();
    assert!(has_neuron(&kept.creature, "a"), "a touches frozen h");
    assert!(has_synapse(&kept.creature, "a", "h"));
    assert!(!has_neuron(&kept.creature, "b"), "b is still bypassed");
    assert_eq!(check_frozen_topology(&input, &kept.creature), Ok(()));
}

/// Frozen dead-end `d` and an unfrozen dead-end `e`, both fed by input-0.
fn two_dead_ends(d_frozen: Option<bool>) -> CreatureExport {
    creature(
        1,
        vec![
            neuron("d", "hidden", "ReLU", d_frozen),
            neuron("e", "hidden", "ReLU", None),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![
            synapse("input-0", "d", 1.0, None),
            synapse("input-0", "e", 1.0, None),
            synapse("input-0", "output-0", 1.0, None),
        ],
    )
}

#[test]
fn post_prune_cleanup_removes_an_unfrozen_dead_end_beside_a_frozen_one() {
    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        ..CompactOptions::default()
    };
    let input = two_dead_ends(Some(true));
    let out = compact_creature(&input, &options).unwrap();
    assert!(has_neuron(&out.creature, "d"));
    assert!(has_synapse(&out.creature, "input-0", "d"));
    assert!(
        !has_neuron(&out.creature, "e"),
        "the unfrozen dead end goes"
    );
    assert!(!has_synapse(&out.creature, "input-0", "e"));
    assert_eq!(check_frozen_topology(&input, &out.creature), Ok(()));
}

/// Frozen dead-end `d` beside an `input-0 -> output-0` edge with a `standard`
/// role and a tag. Cleanup strips the role, which re-keys the tag.
fn dead_end_beside_tagged_role(d_frozen: Option<bool>) -> CreatureExport {
    let mut role = synapse("input-0", "output-0", 1.0, None);
    role.synapse_type = Some("standard".into());
    creature(
        1,
        vec![
            neuron("d", "hidden", "ReLU", d_frozen),
            neuron("output-0", "output", "IDENTITY", None),
        ],
        vec![synapse("input-0", "d", 1.0, None), role],
    )
}

fn compact_with_role_tag(input: &CreatureExport) -> (CreatureExport, CompactionTags) {
    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        ..CompactOptions::default()
    };
    let mut tags = CompactionTags::default();
    tags.synapses.insert(
        ("input-0".into(), "output-0".into(), Some("standard".into())),
        vec![neat_core::compact_tags::CompactTag {
            name: "why".into(),
            value: "kept".into(),
        }],
    );
    let report =
        neat_core::compact_creature_with_tags_until(input, &options, None, &mut tags, || false)
            .unwrap();
    assert_eq!(report.outcome, CompactOutcome::Changed);
    (report.creature, tags)
}

#[test]
fn a_narrowed_cleanup_keeps_the_tags_it_re_keyed() {
    let rekeyed = ("input-0".to_string(), "output-0".to_string(), None);

    // Control: with `d` free, cleanup removes it and the tag follows the edge.
    let (free, free_tags) = compact_with_role_tag(&dead_end_beside_tagged_role(None));
    assert!(!has_neuron(&free, "d"));
    assert_eq!(free_tags.synapses.get(&rekeyed).map(Vec::len), Some(1));

    let input = dead_end_beside_tagged_role(Some(true));
    let (out, tags) = compact_with_role_tag(&input);
    assert!(has_neuron(&out, "d"));
    assert!(has_synapse(&out, "input-0", "d"));
    assert_eq!(check_frozen_topology(&input, &out), Ok(()));
    assert_eq!(
        tags.synapses.get(&rekeyed).map(Vec::len),
        Some(1),
        "the tag follows the role-stripped edge"
    );
}
