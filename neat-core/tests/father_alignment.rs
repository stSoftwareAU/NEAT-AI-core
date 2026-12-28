//! Which father neuron takes the name of which mother neuron (NEAT-AI#4478).
//!
//! `golden/father_alignment.md` says where the recorded answers are from.

use std::collections::HashMap;

use neat_core::creature::CreatureExport;
use neat_core::father_alignment::father_renames_indexed;
use neat_core::{Creature, father_renames};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/father_alignment.json");

fn load(creature: &Value) -> Creature {
    Creature::from_json(&creature.to_string()).unwrap()
}

/// One input and one output, with `hidden` in a chain between them.
fn chain(hidden: &[&str]) -> Value {
    let names = [&["input-0"], hidden, &["output-0"]].concat();
    let neurons = names[1..].iter().map(|&uuid| {
        let kind = if uuid == "output-0" {
            "output"
        } else {
            "hidden"
        };
        json!({ "type": kind, "uuid": uuid, "bias": 0, "squash": "TANH" })
    });
    let synapses = names
        .windows(2)
        .map(|ends| json!({ "fromUUID": ends[0], "toUUID": ends[1], "weight": 1 }));
    json!({
        "input": 1,
        "output": 1,
        "neurons": neurons.collect::<Vec<_>>(),
        "synapses": synapses.collect::<Vec<_>>(),
    })
}

/// The synapses as rows of positions and weights.
fn rows(creature: &Value) -> Vec<f64> {
    let inputs = creature["input"].as_u64().unwrap();
    let mut names: Vec<String> = (0..inputs).map(|i| format!("input-{i}")).collect();
    for neuron in creature["neurons"].as_array().unwrap() {
        names.push(neuron["uuid"].as_str().unwrap().to_owned());
    }
    let place = |end: &Value| names.iter().position(|name| end == name).unwrap() as f64;
    let synapses = creature["synapses"].as_array().unwrap().iter();
    synapses
        .flat_map(|s| {
            let weight = s["weight"].as_f64().unwrap();
            [place(&s["fromUUID"]), place(&s["toUUID"]), weight]
        })
        .collect()
}

fn renames(mother: &Value, father: &Value, threshold: f64) -> Vec<(String, String)> {
    let answer = father_renames_indexed(
        &mother.to_string(),
        &rows(mother),
        &father.to_string(),
        &rows(father),
        threshold,
    );
    serde_json::from_str(&answer.unwrap()).unwrap()
}

fn pair(his: &str, hers: &str) -> (String, String) {
    (his.to_owned(), hers.to_owned())
}

#[test]
fn gives_the_recorded_answers() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    let cases = recorded["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 32);
    for case in cases {
        let name = &case["name"];
        let threshold = case["syntheticAlignmentThreshold"].as_f64().unwrap();
        let (mother, father) = (load(&case["mother"]), load(&case["father"]));
        let aligned = father.aligned_to(&mother, threshold);
        let expected = load(&case["expected"]).to_json().unwrap();
        assert_eq!(aligned.to_json().unwrap(), expected, "{name}");

        // The names alone, from the numbered synapses, are the same names.
        let renames: HashMap<_, _> = renames(&case["mother"], &case["father"], threshold)
            .into_iter()
            .collect();
        let uuids = |creature: &Creature| -> Vec<String> {
            let neurons = creature.structure().neurons.iter();
            neurons.map(|neuron| neuron.uuid.clone()).collect()
        };
        let named = uuids(&father)
            .into_iter()
            .map(|uuid| renames.get(&uuid).cloned().unwrap_or(uuid))
            .collect::<Vec<_>>();
        assert_eq!(named, uuids(&aligned), "{name}");
    }
}

#[test]
fn placeholder_names_are_not_shared() {
    // Each file's `at-1` is another neuron. Were it shared, the parents would be
    // half alike, and location would be off.
    let mother = chain(&["legacy-neuron-at-1", "m"]);
    let father = chain(&["f", "legacy-neuron-at-1"]);
    assert_eq!(
        renames(&mother, &father, 0.2),
        [pair("legacy-neuron-at-1", "m")]
    );
    // His first neuron is where her placeholder is, and keeps its own name.
    let aligned = load(&father).aligned_to(&load(&mother), 0.2);
    assert_eq!(aligned.structure().neurons[0].uuid, "f");

    // The same placeholders and nothing else: neither is given or taken.
    let old = chain(&["legacy-neuron-at-0", "legacy-neuron-at-1"]);
    assert_eq!(renames(&old, &old, 0.2), []);
}

#[test]
fn a_placeholder_is_no_anchor() {
    // They have no input or output in common: only what is beside `f` and `m`
    // could say that they stand in the same place.
    let after = |name: &str| {
        let mother = chain(&[name, "m"]);
        let father = chain(&[name, "f"]).to_string();
        let father = father
            .replace("input-0", "input-1")
            .replace("output-0", "output-1")
            .replace("\"input\":1", "\"input\":2");
        renames(&mother, &serde_json::from_str(&father).unwrap(), 1.0)
    };
    assert_eq!(after("shared"), [pair("f", "m")]);
    assert_eq!(after("legacy-neuron-at-0"), []);
}

#[test]
fn outputs_are_in_the_order_of_their_numbers() {
    // Each hidden neuron is a step from `output-2` and from `output-10`, so it
    // belongs to `output-2`, whatever order the file lists them in.
    let parent = |hidden: &str, input: &str, outputs: [&str; 2]| {
        json!({
            "input": 2,
            "neurons": [
                { "type": "hidden", "uuid": hidden },
                { "type": "output", "uuid": outputs[0] },
                { "type": "output", "uuid": outputs[1] },
            ],
            "synapses": [
                { "fromUUID": input, "toUUID": hidden, "weight": 1 },
                { "fromUUID": hidden, "toUUID": outputs[0], "weight": 1 },
                { "fromUUID": hidden, "toUUID": outputs[1], "weight": 1 },
            ],
        })
    };
    let mother = parent("m", "input-0", ["output-2", "output-10"]);
    let father = parent("f", "input-1", ["output-10", "output-2"]);
    assert_eq!(renames(&mother, &father, 0.2), [pair("f", "m")]);
}

#[test]
fn a_synapse_to_a_missing_neuron_joins_nothing() {
    let mut father = chain(&["f"]);
    let synapses = father["synapses"].as_array_mut().unwrap();
    synapses.push(json!({ "fromUUID": "gone", "toUUID": "f", "weight": 9 }));
    synapses.push(json!({ "fromUUID": "input-7", "toUUID": "f", "weight": -9 }));
    let father: CreatureExport = serde_json::from_value(father).unwrap();
    let mother = load(&chain(&["m"]));
    assert_eq!(
        father_renames(mother.structure(), &father, 0.0),
        [("f", "m")]
    );
    // Nor is either his strongest connection.
    assert_eq!(
        father_renames(mother.structure(), &father, 0.2),
        [("f", "m")]
    );
}

#[test]
fn an_aligned_father_keeps_what_he_carries() {
    let mut father = chain(&["f"]);
    father["tags"] = json!([{ "name": "score", "value": "0.5" }]);
    father["neurons"][0]["tags"] = json!([{ "name": "of", "value": "f" }]);
    father["neurons"][0]["frozen"] = json!(true);
    father["synapses"][0]["tags"] = json!([{ "name": "into", "value": "f" }]);
    father["memetic"] =
        json!({ "generation": 1, "score": 0.5, "biases": { "f": 0.5 }, "weights": [] });
    let father = load(&father);

    let aligned = father.aligned_to(&load(&chain(&["m"])), 0.2);
    assert_eq!(aligned.neuron_tags("m").unwrap().get("of"), Some("f"));
    assert_eq!(aligned.structure().neurons[0].frozen, Some(true));
    let role = neat_core::SynapseType::Standard;
    let tags = aligned.synapse_tags("input-0", "m", role).unwrap();
    assert_eq!(tags.get("into"), Some("f"));
    assert_eq!(aligned.tags().get("score"), Some("0.5"));
    assert!(aligned.memetic().is_none());

    // With his mother's names already, he is as he was.
    assert_eq!(father.aligned_to(&father, 0.2), father);
}

#[test]
fn renames_come_in_the_fathers_order() {
    let (mother, father) = (chain(&["z", "y", "x"]), chain(&["a", "b", "c"]));
    let expected = [pair("a", "z"), pair("b", "y"), pair("c", "x")];
    assert_eq!(renames(&mother, &father, 0.2), expected);

    let (mother, father) = (load(&mother), load(&father));
    let typed = father_renames(mother.structure(), father.structure(), 0.2);
    assert_eq!(typed, [("a", "z"), ("b", "y"), ("c", "x")]);
}

#[test]
fn says_which_parent_cannot_be_read() {
    let good = chain(&["a"]);
    let (good, synapses) = (good.to_string(), rows(&good));
    let of_mother = |mother: &str, rows: &[f64]| {
        father_renames_indexed(mother, rows, &good, &synapses, 0.2).unwrap_err()
    };
    let of_father = |father: &str, rows: &[f64]| {
        father_renames_indexed(&good, &synapses, father, rows, 0.2).unwrap_err()
    };
    for (error, start) in [
        (of_mother("{", &synapses), "the mother: EOF"),
        (of_father("[]", &synapses), "the father: invalid length 0"),
        (of_mother(&good, &[0.0, 1.0]), "the mother: 2 numbers"),
        (
            of_father(&good, &[0.0, 1.0, 1.0, 1.0, 3.0, 1.0]),
            "the father: synapse 1 joins neuron 3, and there are 3",
        ),
        (of_father(&good, &[-1.0, 1.0, 1.0]), "the father: synapse 0"),
        (of_mother(&good, &[0.0, 1.5, 1.0]), "the mother: synapse 0"),
        (
            of_mother(&good, &[f64::NAN, 1.0, 1.0]),
            "the mother: synapse 0",
        ),
        (
            of_father(r#"{"input":4000000000,"neurons":[]}"#, &[]),
            "the father: 4000000000 inputs",
        ),
    ] {
        assert!(error.starts_with(start), "{error}");
    }
}

#[test]
fn reads_escaped_names() {
    let (mother, father) = (chain(&["m\n"]), chain(&["f\""]));
    assert_eq!(renames(&mother, &father, 0.2), [pair("f\"", "m\n")]);
}
