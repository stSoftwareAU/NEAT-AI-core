//! Changing a `Creature` and losing nothing (NEAT-AI#4452).

use neat_core::prune_cleanup::cleanup_orphaned_neurons;
use neat_core::{
    Creature, CreatureError, CreatureLoadError, JsonValue, LoadOptions, SynapseType,
    ValidateOptions,
};

/// One of everything: tags at every level, frozen parts, traces, a memetic
/// record with ancestry, and an `IF` that hears one source in two roles.
const WHOLE: &str = concat!(
    r#"{"semanticVersion":"4.0.0","forwardOnly":true,"neurons":["#,
    r#"{"type":"constant","uuid":"c","bias":1,"frozen":true},"#,
    r#"{"type":"hidden","uuid":"h","bias":0.5,"squash":"IF","tags":[{"name":"born","value":"7"}]},"#,
    r#"{"type":"output","uuid":"output-0","bias":0.1,"squash":"TANH"}],"synapses":["#,
    r#"{"weight":0.3,"fromUUID":"input-0","toUUID":"h","type":"condition"},"#,
    r#"{"weight":1,"fromUUID":"input-1","toUUID":"output-0","tags":[{"name":"via","value":"x"}]},"#,
    r#"{"weight":-0.4,"fromUUID":"c","toUUID":"h","type":"negative","frozen":true},"#,
    r#"{"weight":0.4,"fromUUID":"c","toUUID":"h","type":"positive"},"#,
    r#"{"weight":0.9,"fromUUID":"h","toUUID":"output-0"}],"input":2,"output":1,"#,
    r#""tags":[{"name":"score","value":"-1"}],"#,
    r#""memetic":{"generation":3,"biases":{"h":0.25,"output-0":0.5},"weights":["#,
    r#"{"fromUUID":"input-1","toUUID":"output-0","weight":2},"#,
    r#"{"fromUUID":"h","toUUID":"output-0","weight":3}],"#,
    r#""ancestry":[{"generation":1,"biases":{"h":0.125},"weights":[]}]}}"#,
);

fn whole() -> Creature {
    let creature = Creature::from_json(WHOLE).unwrap();
    assert_eq!(creature.to_json().unwrap(), WHOLE);
    creature
}

/// `WHOLE` with `from` replaced once by `to`.
fn edited(from: &str, to: &str) -> String {
    assert_eq!(WHOLE.matches(from).count(), 1, "{from}");
    WHOLE.replacen(from, to, 1)
}

#[test]
fn a_change_touches_nothing_else() {
    let mut creature = whole();
    creature.set_bias("h", -2.5).unwrap();
    assert_eq!(
        creature.to_json().unwrap(),
        edited(r#""uuid":"h","bias":0.5"#, r#""uuid":"h","bias":-2.5"#)
    );

    let mut creature = whole();
    creature
        .set_weight("c", "h", SynapseType::Positive, 1e-7)
        .unwrap();
    assert_eq!(
        creature.to_json().unwrap(),
        edited(r#""weight":0.4,"#, r#""weight":1e-7,"#)
    );
}

#[test]
fn a_creature_answers_a_record() {
    let creature = Creature::from_json(concat!(
        r#"{"input":2,"output":2,"neurons":["#,
        r#"{"type":"output","uuid":"output-0","bias":0.5,"squash":"IDENTITY"},"#,
        r#"{"type":"output","uuid":"output-1","bias":0,"squash":"ReLU"}],"synapses":["#,
        r#"{"weight":2,"fromUUID":"input-0","toUUID":"output-0"},"#,
        r#"{"weight":-1,"fromUUID":"input-1","toUUID":"output-0"},"#,
        r#"{"weight":1,"fromUUID":"input-1","toUUID":"output-1"}]}"#,
    ))
    .unwrap();
    assert_eq!(creature.activate(&[1.0, -4.0]).unwrap(), [6.5, 0.0]);
    assert_eq!(creature.activate(&[0.25, 3.0]).unwrap(), [-2.0, 3.0]);

    for inputs in [&[1.0][..], &[1.0, 2.0, 3.0]] {
        let refused = creature.activate(inputs).unwrap_err();
        let expected = format!("The creature has 2 inputs, and the record {}", inputs.len());
        assert_eq!(refused.to_string(), expected);
        assert!(matches!(
            refused,
            CreatureError::WrongRecordWidth { expected: 2, found } if found == inputs.len()
        ));
    }
}

#[test]
fn a_creature_with_feedback_starts_afresh_for_each_record() {
    let creature = Creature::from_json(concat!(
        r#"{"input":1,"output":1,"neurons":["#,
        r#"{"type":"output","uuid":"output-0","bias":0,"squash":"IDENTITY"}],"synapses":["#,
        r#"{"weight":1,"fromUUID":"input-0","toUUID":"output-0"},"#,
        r#"{"weight":1,"fromUUID":"output-0","toUUID":"output-0"}]}"#,
    ))
    .unwrap();
    assert_eq!(creature.activate(&[1.0]).unwrap(), [1.0]);
    assert_eq!(creature.activate(&[1.0]).unwrap(), [1.0]);
}

#[test]
fn neurons_and_synapses_freeze_and_thaw() {
    let mut creature = whole();
    creature.set_neuron_frozen("output-0", true).unwrap();
    creature.set_neuron_frozen("c", false).unwrap();
    assert!(!creature.to_json().unwrap().contains(r#""bias":1,"frozen""#));
    creature.set_neuron_frozen("c", true).unwrap();
    assert_eq!(
        creature.to_json().unwrap(),
        edited(
            r#""bias":0.1,"squash":"TANH""#,
            r#""bias":0.1,"squash":"TANH","frozen":true"#
        )
    );

    let mut creature = whole();
    creature
        .set_synapse_frozen("c", "h", SynapseType::Negative, false)
        .unwrap();
    assert_eq!(
        creature.to_json().unwrap(),
        edited(r#""type":"negative","frozen":true"#, r#""type":"negative""#)
    );
    assert!(creature.set_neuron_frozen("nobody", true).is_err());
    assert!(
        creature
            .set_synapse_frozen("h", "c", SynapseType::Standard, true)
            .is_err()
    );
}

#[test]
fn tags_change_in_place_at_every_level() {
    let mut creature = whole();
    creature.tags_mut().set("score", "-0.5");
    creature.tags_mut().set("approach", "graft");
    assert_eq!(creature.tags().get("score"), Some("-0.5"));
    assert_eq!(creature.tags().as_slice().len(), 2);
    assert_eq!(
        creature.to_json().unwrap(),
        edited(
            r#"[{"name":"score","value":"-1"}]"#,
            r#"[{"name":"score","value":"-0.5"},{"name":"approach","value":"graft"}]"#
        )
    );

    let mut creature = whole();
    assert!(creature.neuron_tags_mut("h").unwrap().remove("born"));
    assert!(!creature.neuron_tags_mut("h").unwrap().remove("born"));
    assert_eq!(creature.neuron_tags("h").unwrap().get("born"), None);
    creature
        .synapse_tags_mut("c", "h", SynapseType::Positive)
        .unwrap()
        .set("why", "test");
    assert!(creature.neuron_tags("c").unwrap().is_empty());
    let saved = creature.to_json().unwrap();
    assert!(!saved.contains(r#""tags":[]"#), "{saved}");
    assert!(saved.contains(r#""type":"positive","tags":[{"name":"why","value":"test"}]"#));
    let again = Creature::from_json(&saved).unwrap();
    assert_eq!(again.to_json().unwrap(), saved);
    assert_eq!(
        again
            .synapse_tags("c", "h", SynapseType::Positive)
            .and_then(|tags| tags.get("why")),
        Some("test")
    );
    assert!(creature.neuron_tags_mut("nobody").is_none());
}

#[test]
fn a_synapse_joins_in_its_canonical_place_and_leaves_with_its_history() {
    let mut creature = whole();
    creature
        .connect("input-0", "output-0", SynapseType::Standard, 0.125)
        .unwrap();
    let added = edited(
        r#""type":"condition"},"#,
        r#""type":"condition"},{"weight":0.125,"fromUUID":"input-0","toUUID":"output-0"},"#,
    );
    assert_eq!(creature.to_json().unwrap(), added);
    assert_eq!(
        creature
            .synapse_tags("input-1", "output-0", SynapseType::Standard)
            .and_then(|tags| tags.get("via")),
        Some("x"),
        "tags moved with their synapse"
    );

    assert!(creature.disconnect("input-0", "output-0", SynapseType::Standard));
    assert!(!creature.disconnect("input-0", "output-0", SynapseType::Standard));
    assert_eq!(creature.to_json().unwrap(), WHOLE);

    assert!(creature.disconnect("input-1", "output-0", SynapseType::Standard));
    let saved = creature.to_json().unwrap();
    assert!(!saved.contains("input-1"), "{saved}");
    assert!(saved.contains(r#""weights":[{"fromUUID":"h","toUUID":"output-0","weight":3}]"#));
}

#[test]
fn a_change_that_breaks_a_rule_is_refused_and_changes_nothing() {
    use SynapseType::{Condition, Standard};
    let mut creature = whole();
    let refusals = [
        ("MISSING_NEURON", creature.set_bias("nobody", 1.0)),
        ("MISSING_NEURON", creature.set_bias("input-0", 1.0)),
        ("INVALID_NEURON_BIAS", creature.set_bias("h", f64::NAN)),
        (
            "INVALID_CONNECTION",
            creature.set_weight("c", "output-0", Standard, 1.0),
        ),
        (
            "INVALID_SYNAPSE_WEIGHT",
            creature.set_weight("h", "output-0", Standard, f64::INFINITY),
        ),
        (
            "MISSING_NEURON",
            creature.connect("input-2", "output-0", Standard, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("c", "input-0", Standard, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("input-0", "c", Standard, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("output-0", "h", Standard, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("h", "h", Standard, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("h", "output-0", Condition, 1.0),
        ),
        (
            "INVALID_CONNECTION",
            creature.connect("input-0", "h", Condition, 1.0),
        ),
        (
            "INVALID_SYNAPSE_WEIGHT",
            creature.connect("c", "output-0", Standard, f64::NAN),
        ),
    ];
    for (place, (reason, result)) in refusals.into_iter().enumerate() {
        assert_eq!(result.unwrap_err().reason, reason, "refusal {place}");
    }
    assert_eq!(creature.to_json().unwrap(), WHOLE);
}

/// What compaction, pruning and grafting do: they take and give back a
/// `CreatureExport`, which cannot hold a trace or a synapse's tags.
#[test]
fn a_rewrite_of_the_structure_keeps_what_the_structure_cannot_hold() {
    let traced = WHOLE
        .replacen(
            r#""frozen":true}"#,
            r#""frozen":true},{"type":"hidden","uuid":"dead","bias":0,"squash":"TANH"}"#,
            1,
        )
        .replacen(
            r#"{"weight":0.9,"fromUUID":"h","toUUID":"output-0"}"#,
            r#"{"weight":0.9,"fromUUID":"h","toUUID":"output-0","trace":{"count":4}}"#,
            1,
        );
    let mut creature = Creature::from_json(&traced).unwrap();
    let cleaned = cleanup_orphaned_neurons(creature.structure()).unwrap();
    assert_eq!(cleaned.removed, 1);
    creature.replace_structure(cleaned.creature);
    assert_eq!(creature.to_json().unwrap(), WHOLE);
    let trace = creature
        .synapse_trace("h", "output-0", SynapseType::Standard)
        .unwrap();
    assert_eq!(trace.get("count").and_then(JsonValue::as_number), Some(4.0));
    assert!(creature.neuron_trace("h").is_none());
}

#[test]
fn the_export_carries_the_tags_and_the_memetic_record() {
    let export = whole().export();
    let hidden = &export.neurons[1];
    assert_eq!(hidden.uuid, "h");
    let tags = serde_json::to_value(hidden.tags.as_ref().unwrap()).unwrap();
    assert_eq!(tags, serde_json::json!([{ "name": "born", "value": "7" }]));
    let memetic = export.memetic.unwrap();
    assert_eq!(memetic.biases["h"], 0.25);
    assert_eq!(memetic.extra["ancestry"].as_array().map(Vec::len), Some(1));
    assert!(whole().structure().memetic.is_none());
}

#[test]
fn checking_uses_the_rules_every_other_creature_is_held_to() {
    let mut creature = whole();
    let stats = creature.validate(&ValidateOptions::default()).unwrap();
    assert_eq!((stats.input, stats.hidden, stats.output), (2, 1, 1));
    assert!(creature.disconnect("c", "h", SynapseType::Negative));
    let failure = creature.validate(&ValidateOptions::default()).unwrap_err();
    assert_eq!(failure.reason, "IF_CONDITIONS");

    let options = LoadOptions {
        validate: true,
        ..LoadOptions::default()
    };
    let refused = Creature::load(&creature.to_json().unwrap(), &options).unwrap_err();
    assert_eq!(
        refused.to_string(),
        CreatureLoadError::from(failure).to_string()
    );
}

#[test]
fn the_memetic_record_can_be_dropped() {
    let mut creature = whole();
    assert!(creature.memetic().is_some());
    creature.clear_memetic();
    let start = WHOLE.find(r#","memetic""#).unwrap();
    assert_eq!(
        creature.to_json().unwrap(),
        format!("{}}}", &WHOLE[..start])
    );
}
