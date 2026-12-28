//! How alike two parents are (NEAT-AI#4477).
//!
//! `golden/genetic_distance.md` says where the recorded answers are from.

use neat_core::creature_load::is_placeholder_uuid;
use neat_core::genetic_distance::genetic_compatibility_json;
use neat_core::{Creature, genetic_compatibility};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/genetic_distance.json");

fn load(creature: &Value) -> Creature {
    Creature::from_json(&creature.to_string()).unwrap()
}

#[test]
fn gives_the_recorded_answers() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    let cases = recorded["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 11);
    for case in cases {
        let (mother, father) = (load(&case["mother"]), load(&case["father"]));
        let expected = case["expected"].as_f64().unwrap();
        let name = &case["name"];
        assert_eq!(mother.genetic_compatibility(&father), expected, "{name}");
        assert_eq!(father.genetic_compatibility(&mother), expected, "{name}");
    }
}

#[test]
fn a_uuid_given_twice_counts_once() {
    assert_eq!(genetic_compatibility(["a", "a", "b"], ["a", "c", "d"]), 0.5);
}

#[test]
fn placeholder_uuids_are_not_shared_ancestry() {
    let placeholders = ["legacy-neuron-at-0", "legacy-neuron-1000007"];
    assert!(placeholders.iter().all(|uuid| is_placeholder_uuid(uuid)));
    assert_eq!(genetic_compatibility(placeholders, placeholders), 0.0);

    // They still count towards the size of the parent that has them.
    let [placed, numbered] = placeholders;
    assert_eq!(
        genetic_compatibility(["a", placed], ["a", placed, numbered]),
        0.5
    );
}

#[test]
fn two_files_older_than_uuids_share_no_hidden_neuron() {
    let creature = load(&json!({
        "input": 1,
        "output": 1,
        "neurons": [
            { "type": "hidden", "bias": 0, "squash": "TANH" },
            { "type": "output", "uuid": "output-0", "bias": 0, "squash": "IDENTITY" }
        ],
        "synapses": [
            { "from": 0, "to": 1, "weight": 1 },
            { "from": 1, "to": 2, "weight": 1 }
        ]
    }));
    let hidden = &creature.structure().neurons[0].uuid;
    assert!(is_placeholder_uuid(hidden), "{hidden}");
    assert_eq!(creature.genetic_compatibility(&creature), 0.0);
}

#[test]
fn reads_uuids_from_json() {
    let answer = |mother: &str, father: &str| genetic_compatibility_json(mother, father);
    assert_eq!(answer(r#"["a","b\n"]"#, r#"["b\n","c","d"]"#), Ok(0.5));
    assert_eq!(answer("[]", r#"["a"]"#), Ok(1.0));

    let error = answer("[]", "[1]").unwrap_err();
    assert!(
        error.starts_with("the father's hidden neurons: "),
        "{error}"
    );
    let error = answer("{", "[]").unwrap_err();
    assert!(
        error.starts_with("the mother's hidden neurons: "),
        "{error}"
    );
}
