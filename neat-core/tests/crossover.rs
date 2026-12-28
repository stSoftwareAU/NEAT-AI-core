//! Making a child of two parents (NEAT-AI#4479).
//!
//! `golden/crossover.md` says where the recorded children are from.

use std::cell::RefCell;

use neat_core::crossover::{BreedOptions, CrossoverError};
use neat_core::{Creature, breed_json};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/crossover.json");

/// A parent as NEAT-AI read it: forward-only, unless its file says otherwise.
fn load(parent: &Value) -> Creature {
    let mut parent = parent.clone();
    let fields = parent.as_object_mut().unwrap();
    fields.entry("forwardOnly").or_insert(true.into());
    Creature::from_json(&parent.to_string()).unwrap()
}

/// `case`'s child, bred with its random answers, and how many were left over.
fn breed(case: &Value) -> (Option<Value>, usize) {
    let list = |key: &str| {
        let mut answers = case[key].as_array().unwrap().clone();
        answers.reverse();
        RefCell::new(answers)
    };
    let (draws, uuids) = (list("draws"), list("uuids"));
    let options: BreedOptions = serde_json::from_value(case["options"].clone()).unwrap();
    let child = load(&case["mother"])
        .breed(
            &load(&case["father"]),
            &options,
            &mut || draws.borrow_mut().pop().unwrap().as_f64().unwrap(),
            &mut || {
                uuids
                    .borrow_mut()
                    .pop()
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_owned()
            },
        )
        .unwrap();
    let child = child.map(|child| serde_json::from_str(&child.to_json().unwrap()).unwrap());
    (child, draws.borrow().len() + uuids.borrow().len())
}

/// Every child, and every random answer, is the one that NEAT-AI's TypeScript
/// recorded. The memetic record is NEAT-AI's to make.
#[test]
fn makes_the_recorded_children() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    let mut wrong = Vec::new();
    for case in recorded["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut expected = case["expected"].clone();
        if let Some(child) = expected.as_object_mut() {
            child.remove("memetic");
        }
        let answer = std::panic::catch_unwind(|| breed(case));
        match answer {
            Ok((child, 0)) if child.clone().unwrap_or_default() == expected => {}
            Ok((child, left)) => wrong.push(format!(
                "{name}: {left} random answers left\n  made {}\n  not  {expected}",
                child.unwrap_or_default()
            )),
            Err(_) => wrong.push(format!("{name}: panicked")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A forward-only creature of one input and one output. Each hidden neuron is a
/// name and its bias, each synapse the names it is from and to.
fn creature(hidden: &[(&str, f64)], synapses: &[(&str, &str)]) -> Value {
    let hidden = hidden.iter().map(
        |(uuid, bias)| json!({ "type": "hidden", "uuid": uuid, "bias": bias, "squash": "TANH" }),
    );
    let output = json!({ "type": "output", "uuid": "output-0", "bias": 0, "squash": "TANH" });
    let synapse =
        |(from, to): &(&str, &str)| json!({ "fromUUID": from, "toUUID": to, "weight": 1 });
    json!({
        "input": 1, "output": 1, "forwardOnly": true,
        "neurons": hidden.chain([output]).collect::<Vec<_>>(),
        "synapses": synapses.iter().map(synapse).collect::<Vec<_>>(),
    })
}

/// Parents whose child has a `legacy-neuron-1` of each, when `s` is the mother's
/// and the output the father's.
fn same_placeholder() -> (Value, Value) {
    let mother = creature(
        &[("legacy-neuron-1", 1.0), ("s", 2.0)],
        &[
            ("input-0", "legacy-neuron-1"),
            ("legacy-neuron-1", "s"),
            ("s", "output-0"),
        ],
    );
    let father = creature(
        &[("legacy-neuron-1", 3.0), ("s", 4.0)],
        &[
            ("input-0", "legacy-neuron-1"),
            ("input-0", "s"),
            ("s", "output-0"),
            ("legacy-neuron-1", "output-0"),
        ],
    );
    (mother, father)
}

/// What `breed_json` answers when its callbacks give `draws` and `uuids` in turn,
/// and throw when these run out.
fn answer(mother: &Value, father: &Value, draws: &[f64], uuids: &[&str]) -> Value {
    let (mut draws, mut uuids) = (draws.iter(), uuids.iter());
    let response = breed_json(
        &json!({ "mother": mother, "father": father }).to_string(),
        || draws.next().copied().ok_or("no draw is left".to_owned()),
        || {
            let uuid = uuids.next().copied().map(str::to_owned);
            uuid.ok_or("no UUID is left".to_owned())
        },
    );
    serde_json::from_str(&response).unwrap()
}

/// The draws for [`same_placeholder`]: the father's placeholder is not picked,
/// nor is his `s`, but his output is, and it hears the placeholder. The last is
/// for the input.
const PICKS: [f64; 4] = [0.0, 0.0, 0.9, 0.0];

/// A placeholder is made up for a neuron that had no UUID, so two parents that
/// both have one do not have the same neuron.
#[test]
fn a_placeholder_in_both_parents_is_two_neurons() {
    let (mother, father) = same_placeholder();
    // A UUID that the child has is not used again.
    let answer = answer(&mother, &father, &PICKS, &["s", "new"]);
    let neurons = answer["creature"]["neurons"].as_array().unwrap();
    let mut hidden: Vec<_> = neurons[..3]
        .iter()
        .map(|n| (&n["uuid"], &n["bias"]))
        .collect();
    hidden.sort_by_key(|(_, bias)| bias.as_i64());
    let names = [&json!("legacy-neuron-1"), &json!("s"), &json!("new")];
    let biases = [&json!(1), &json!(2), &json!(3)];
    assert_eq!(hidden, names.into_iter().zip(biases).collect::<Vec<_>>());
}

#[test]
fn a_callback_that_fails_makes_no_child() {
    let (mother, father) = same_placeholder();
    let message = |draws: &[f64], uuids: &[&str]| {
        let answer = answer(&mother, &father, draws, uuids);
        assert_eq!(answer["ok"], false);
        assert_eq!(answer["failure"]["class"], "AssertionError");
        answer["failure"]["message"].as_str().unwrap().to_owned()
    };
    assert_eq!(message(&PICKS[..3], &["new"]), "no draw is left");
    assert_eq!(message(&PICKS, &["s"]), "no UUID is left");
    assert_eq!(
        message(&PICKS, &[""]),
        "A new neuron cannot have the UUID ''"
    );
    assert_eq!(
        message(&PICKS, &["s"; 1_000]),
        "A new neuron cannot have the UUID 's'"
    );
    assert_eq!(
        message(&[1.0], &[]),
        "A random draw must be in [0, 1), got 1"
    );
}

#[test]
fn a_copy_of_a_parent_is_no_child() {
    let (mother, _) = same_placeholder();
    let answer = answer(&mother, &mother, &[0.0; 4], &[]);
    assert_eq!(answer, json!({ "ok": true }));
}

#[test]
fn parents_that_do_not_fit_together_are_refused() {
    let (mother, father) = same_placeholder();
    let mut wider = father.clone();
    wider["input"] = json!(2);
    let refused = answer(&mother, &wider, &[], &[]);
    let error = Creature::from_json(&mother.to_string())
        .unwrap()
        .breed(
            &Creature::from_json(&wider.to_string()).unwrap(),
            &BreedOptions::default(),
            &mut || unreachable!(),
            &mut || unreachable!(),
        )
        .unwrap_err();
    assert!(matches!(error, CrossoverError::NotOneShape));
    assert_eq!(refused["failure"]["message"], error.to_string());

    let mut broken = father.clone();
    broken["synapses"][0]["toUUID"] = json!("nowhere");
    let unread = answer(&mother, &broken, &[], &[]);
    let message = unread["failure"]["message"].as_str().unwrap();
    assert!(message.contains("TO is undefined"), "{message}");
}

#[test]
fn a_request_with_an_unknown_field_is_malformed() {
    let (mother, father) = same_placeholder();
    let request = json!({ "mother": mother, "father": father, "options": { "graft": 1 } });
    let response = breed_json(&request.to_string(), || unreachable!(), || unreachable!());
    let response: Value = serde_json::from_str(&response).unwrap();
    assert_eq!(response["failure"]["malformed"], true, "{response}");
}
