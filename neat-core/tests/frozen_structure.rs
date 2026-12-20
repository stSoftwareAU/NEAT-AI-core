//! NEAT-AI's frozen structure rule and its refit lever (NEAT-AI#4338).
//!
//! The expectations are ported from NEAT-AI's own `FrozenStructure.ts` and
//! `test/transfer/FrozenRefit.ts`, which this rule replaces: a frozen neuron
//! keeps its type, bias, squash and inward synapses; links out of it are free.
//! Each refusal sits beside the same edit accepted without the frozen mark, or
//! under the older topology rule, so the rule is what decides.

use neat_core::{
    CreatureExport, FrozenCheck, FrozenRefitError, FrozenRefitTarget, FrozenTopologyError,
    NeuronExport, SynapseExport, SynapseType, check_frozen_structure, check_frozen_structure_json,
    check_frozen_topology, refit_frozen, refit_frozen_json, refit_frozen_synapse,
};
use serde_json::{Value, json};

fn neuron(uuid: &str, kind: &str, bias: f64, squash: &str, frozen: bool) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: kind.into(),
        uuid: uuid.into(),
        bias,
        squash: Some(squash.into()),
        tags: None,
        frozen: frozen.then_some(true),
    }
}

fn synapse(from: &str, to: &str, weight: f64, frozen: bool) -> SynapseExport {
    SynapseExport {
        from_uuid: from.into(),
        to_uuid: to.into(),
        weight,
        synapse_type: None,
        frozen: frozen.then_some(true),
    }
}

/// input-0 and input-1 feed `hidden-a` (frozen when asked, bias 0.1), which
/// feeds output-0. The synapse input-0 -> hidden-a is frozen at 0.3.
fn fixture(hidden_frozen: bool) -> CreatureExport {
    CreatureExport {
        input: 2,
        output: 1,
        neurons: vec![
            neuron("hidden-a", "hidden", 0.1, "LOGISTIC", hidden_frozen),
            neuron("output-0", "output", 0.2, "IDENTITY", false),
        ],
        synapses: vec![
            synapse("input-0", "hidden-a", 0.3, true),
            synapse("input-1", "hidden-a", 0.4, false),
            synapse("hidden-a", "output-0", 0.6, false),
        ],
        semantic_version: None,
        forward_only: false,
        memetic: None,
    }
}

fn structure(before: &CreatureExport, after: &CreatureExport) -> Result<(), FrozenTopologyError> {
    check_frozen_structure(before, after, FrozenCheck::default())
}

fn allowing_absent(
    before: &CreatureExport,
    after: &CreatureExport,
) -> Result<(), FrozenTopologyError> {
    check_frozen_structure(
        before,
        after,
        FrozenCheck {
            require_present: false,
        },
    )
}

fn hidden_mut(c: &mut CreatureExport) -> &mut NeuronExport {
    c.neurons.iter_mut().find(|n| n.uuid == "hidden-a").unwrap()
}

#[test]
fn an_unchanged_creature_keeps_its_frozen_structure() {
    let before = fixture(true);
    assert_eq!(structure(&before, &before.clone()), Ok(()));
}

#[test]
fn a_frozen_neurons_bias_is_fixed_and_an_unfrozen_one_is_free() {
    let before = fixture(true);
    let mut after = before.clone();
    hidden_mut(&mut after).bias = 0.25;
    assert_eq!(
        structure(&before, &after),
        Err(FrozenTopologyError::BiasChanged {
            uuid: "hidden-a".into(),
            before: 0.1,
            after: 0.25,
        })
    );
    // The topology rule leaves bias free, and is unchanged by this rule.
    assert_eq!(check_frozen_topology(&before, &after), Ok(()));

    let free = fixture(false);
    let mut moved = free.clone();
    hidden_mut(&mut moved).bias = 0.25;
    assert_eq!(structure(&free, &moved), Ok(()));
}

#[test]
fn a_bias_is_compared_bit_for_bit() {
    let mut before = fixture(true);
    hidden_mut(&mut before).bias = 0.0;
    let mut after = before.clone();
    hidden_mut(&mut after).bias = -0.0;
    assert!(matches!(
        structure(&before, &after),
        Err(FrozenTopologyError::BiasChanged { .. })
    ));
}

#[test]
fn links_out_of_a_frozen_neuron_may_be_added_or_removed() {
    let before = fixture(true);

    let mut added = before.clone();
    added
        .neurons
        .insert(1, neuron("hidden-b", "hidden", 0.0, "IDENTITY", false));
    added
        .synapses
        .push(synapse("hidden-a", "hidden-b", 1.0, false));
    added
        .synapses
        .push(synapse("hidden-b", "output-0", 1.0, false));
    assert_eq!(structure(&before, &added), Ok(()));
    // The topology rule fixes every link touching the neuron.
    assert_eq!(
        check_frozen_topology(&before, &added),
        Err(FrozenTopologyError::SynapseAdded {
            from_uuid: "hidden-a".into(),
            to_uuid: "hidden-b".into(),
            role: None,
        })
    );

    let mut removed = before.clone();
    removed.synapses.retain(|s| s.from_uuid != "hidden-a");
    assert_eq!(structure(&before, &removed), Ok(()));
    assert!(check_frozen_topology(&before, &removed).is_err());
}

#[test]
fn links_into_a_frozen_neuron_are_fixed_but_their_unfrozen_weights_are_not() {
    let before = fixture(true);

    let mut added = before.clone();
    added
        .synapses
        .push(synapse("hidden-a", "hidden-a", 0.5, false));
    assert_eq!(
        structure(&before, &added),
        Err(FrozenTopologyError::SynapseAdded {
            from_uuid: "hidden-a".into(),
            to_uuid: "hidden-a".into(),
            role: None,
        })
    );

    let mut removed = before.clone();
    removed.synapses.retain(|s| s.from_uuid != "input-1");
    assert_eq!(
        structure(&before, &removed),
        Err(FrozenTopologyError::SynapseRemoved {
            from_uuid: "input-1".into(),
            to_uuid: "hidden-a".into(),
            role: None,
        })
    );

    let mut reweighted = before.clone();
    reweighted.synapses[1].weight = -3.0;
    assert_eq!(structure(&before, &reweighted), Ok(()));

    // Without the frozen mark on the neuron the same inward edits are free.
    let free = fixture(false);
    let mut free_removed = free.clone();
    free_removed.synapses.retain(|s| s.from_uuid != "input-1");
    assert_eq!(structure(&free, &free_removed), Ok(()));
}

#[test]
fn a_frozen_neuron_keeps_its_type_squash_and_mark() {
    let before = fixture(true);

    let mut squashed = before.clone();
    hidden_mut(&mut squashed).squash = Some("TANH".into());
    assert_eq!(
        structure(&before, &squashed),
        Err(FrozenTopologyError::NeuronChanged {
            uuid: "hidden-a".into()
        })
    );

    let mut unmarked = before.clone();
    hidden_mut(&mut unmarked).frozen = None;
    assert_eq!(
        structure(&before, &unmarked),
        Err(FrozenTopologyError::MarkDropped {
            uuid: "hidden-a".into()
        })
    );
}

#[test]
fn a_frozen_synapse_keeps_its_weight_and_mark() {
    let before = fixture(false);

    let mut moved = before.clone();
    moved.synapses[0].weight = 0.35;
    assert_eq!(
        structure(&before, &moved),
        Err(FrozenTopologyError::WeightChanged {
            from_uuid: "input-0".into(),
            to_uuid: "hidden-a".into(),
            role: None,
            before: 0.3,
            after: 0.35,
        })
    );

    let mut unmarked = before.clone();
    unmarked.synapses[0].frozen = None;
    assert_eq!(
        structure(&before, &unmarked),
        Err(FrozenTopologyError::SynapseMarkDropped {
            from_uuid: "input-0".into(),
            to_uuid: "hidden-a".into(),
            role: None,
        })
    );
}

#[test]
fn a_missing_frozen_part_is_refused_unless_absence_is_allowed() {
    let before = fixture(true);

    // The child of a crossover took neither the frozen neuron nor its links.
    let mut dropped = before.clone();
    dropped.neurons.retain(|n| n.uuid != "hidden-a");
    dropped
        .synapses
        .retain(|s| s.to_uuid != "hidden-a" && s.from_uuid != "hidden-a");
    assert_eq!(
        structure(&before, &dropped),
        Err(FrozenTopologyError::NeuronRemoved {
            uuid: "hidden-a".into()
        })
    );
    assert_eq!(allowing_absent(&before, &dropped), Ok(()));

    // A frozen part that is present must still be intact.
    let mut moved = before.clone();
    hidden_mut(&mut moved).bias = 0.9;
    assert!(matches!(
        allowing_absent(&before, &moved),
        Err(FrozenTopologyError::BiasChanged { .. })
    ));
    let mut reweighted = before.clone();
    reweighted.synapses[0].weight = 0.31;
    assert!(matches!(
        allowing_absent(&before, &reweighted),
        Err(FrozenTopologyError::WeightChanged { .. })
    ));
}

#[test]
fn a_frozen_synapse_into_an_unfrozen_neuron_may_be_absent_when_allowed() {
    let mut before = fixture(false);
    before.synapses[2].frozen = Some(true);
    let mut dropped = before.clone();
    dropped.synapses.remove(2);
    assert_eq!(
        structure(&before, &dropped),
        Err(FrozenTopologyError::SynapseRemoved {
            from_uuid: "hidden-a".into(),
            to_uuid: "output-0".into(),
            role: None,
        })
    );
    assert_eq!(allowing_absent(&before, &dropped), Ok(()));
}

#[test]
fn a_bias_refit_changes_only_that_bias() {
    let before = fixture(true);
    let mut after = before.clone();
    refit_frozen(
        &mut after,
        FrozenRefitTarget::Bias { neuron: "hidden-a" },
        -1.25,
    )
    .unwrap();
    let mut expected = before.clone();
    hidden_mut(&mut expected).bias = -1.25;
    assert_eq!(after, expected);
    assert_eq!(hidden_mut(&mut after).frozen, Some(true));
}

#[test]
fn a_bias_refit_refuses_a_missing_unfrozen_or_non_finite_target() {
    let frozen = fixture(true);
    let cases = [
        (frozen.clone(), "nope", 1.0, FrozenRefitError::NoSuchNeuron),
        (fixture(false), "hidden-a", 1.0, FrozenRefitError::NotFrozen),
        (
            frozen.clone(),
            "hidden-a",
            f64::NAN,
            FrozenRefitError::NonFinite { weight: f64::NAN },
        ),
        (
            frozen.clone(),
            "hidden-a",
            1e39,
            FrozenRefitError::NonFinite { weight: 1e39 },
        ),
    ];
    for (creature, uuid, value, expected) in cases {
        let mut c = creature.clone();
        let error =
            refit_frozen(&mut c, FrozenRefitTarget::Bias { neuron: uuid }, value).unwrap_err();
        // NaN never equals itself, so compare the variant and the creature.
        assert_eq!(
            std::mem::discriminant(&error),
            std::mem::discriminant(&expected)
        );
        assert_eq!(c, creature, "a refused refit leaves the creature alone");
    }
}

#[test]
fn a_weight_refit_with_no_role_finds_the_pairs_only_synapse_whatever_its_role() {
    let mut before = fixture(false);
    before.synapses[0].synapse_type = Some("negative".into());

    let mut after = before.clone();
    refit_frozen(
        &mut after,
        FrozenRefitTarget::Weight {
            from: "input-0",
            to: "hidden-a",
            role: None,
        },
        0.75,
    )
    .unwrap();
    assert_eq!(after.synapses[0].weight, 0.75);
    assert_eq!(after.synapses[1..], before.synapses[1..]);

    // The older lever still reads no role as the untyped one.
    let mut untouched = before.clone();
    assert_eq!(
        refit_frozen_synapse(&mut untouched, "input-0", "hidden-a", None, 0.75),
        Err(FrozenRefitError::NotFound)
    );
}

#[test]
fn a_weight_refit_needs_the_role_when_the_pair_carries_two() {
    let mut before = fixture(false);
    let mut second = synapse("input-0", "hidden-a", 0.9, true);
    second.synapse_type = Some("positive".into());
    before.synapses.push(second);

    let mut c = before.clone();
    assert_eq!(
        refit_frozen(
            &mut c,
            FrozenRefitTarget::Weight {
                from: "input-0",
                to: "hidden-a",
                role: None,
            },
            2.0,
        ),
        Err(FrozenRefitError::Ambiguous { count: 2 })
    );
    assert_eq!(c, before);

    refit_frozen(
        &mut c,
        FrozenRefitTarget::Weight {
            from: "input-0",
            to: "hidden-a",
            role: Some(SynapseType::Positive),
        },
        2.0,
    )
    .unwrap();
    assert_eq!(c.synapses[3].weight, 2.0);
    assert_eq!(c.synapses[0].weight, 0.3);
}

fn answer(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn the_json_check_answers_ok_or_names_the_violation() {
    let before = fixture(true);
    let mut after = before.clone();
    hidden_mut(&mut after).bias = 0.25;

    let ok = answer(&check_frozen_structure_json(
        &json!({ "before": before, "after": before }).to_string(),
    ));
    assert_eq!(ok, json!({ "ok": true }));

    let refused = answer(&check_frozen_structure_json(
        &json!({ "before": before, "after": after }).to_string(),
    ));
    assert_eq!(refused["ok"], json!(false));
    assert_eq!(refused["violation"]["kind"], json!("BIAS_CHANGED"));
    assert_eq!(
        refused["violation"]["message"],
        json!("frozen neuron hidden-a changed bias from 0.1 to 0.25")
    );

    let mut dropped = before.clone();
    dropped.neurons.retain(|n| n.uuid != "hidden-a");
    dropped
        .synapses
        .retain(|s| s.to_uuid != "hidden-a" && s.from_uuid != "hidden-a");
    let allowed = answer(&check_frozen_structure_json(
        &json!({ "before": before, "after": dropped, "requirePresent": false }).to_string(),
    ));
    assert_eq!(allowed, json!({ "ok": true }));
}

#[test]
fn the_json_check_refuses_a_misspelt_key_as_malformed() {
    let before = fixture(true);
    let answer = answer(&check_frozen_structure_json(
        &json!({ "before": before, "after": before, "requirePresnt": false }).to_string(),
    ));
    assert_eq!(answer["ok"], json!(false));
    assert_eq!(answer["failure"]["malformed"], json!(true));
    assert_eq!(answer["failure"]["reason"], json!("MALFORMED_REQUEST"));
}

#[test]
fn the_json_refit_answers_with_the_new_creature_or_the_reason() {
    let before = fixture(true);
    let done = answer(&refit_frozen_json(
        &json!({
            "creature": before,
            "target": { "kind": "weight", "from": "input-0", "to": "hidden-a" },
            "value": -2.0
        })
        .to_string(),
    ));
    assert_eq!(done["ok"], json!(true));
    let creature: CreatureExport = serde_json::from_value(done["creature"].clone()).unwrap();
    let mut expected = before.clone();
    expected.synapses[0].weight = -2.0;
    assert_eq!(creature, expected);

    let refused = answer(&refit_frozen_json(
        &json!({
            "creature": fixture(false),
            "target": { "kind": "bias", "neuron": "hidden-a" },
            "value": 1.0
        })
        .to_string(),
    ));
    assert_eq!(refused["ok"], json!(false));
    assert_eq!(refused["failure"]["reason"], json!("NOT_FROZEN"));
    assert_eq!(refused["failure"]["malformed"], json!(false));

    let unknown_role = answer(&refit_frozen_json(
        &json!({
            "creature": before,
            "target": { "kind": "weight", "from": "input-0", "to": "hidden-a", "type": "POSITIVE" },
            "value": 1.0
        })
        .to_string(),
    ));
    assert_eq!(unknown_role["failure"]["malformed"], json!(true));
}
