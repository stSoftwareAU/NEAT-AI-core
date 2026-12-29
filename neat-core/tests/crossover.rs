//! Making a child of two parents (NEAT-AI#4479).
//!
//! `golden/crossover.md` says where the recorded children are from.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use neat_core::creature_validate::ValidateOptions;
use neat_core::crossover::{BreedOptions, CrossoverError};
use neat_core::{BredChild, Creature, breed_json};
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
/// recorded. The memetic record comes with [`breed_json`].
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

/// The neurons of `creature` by UUID, each with its type, bias, squash and
/// whether it is frozen, and with the source and role of each synapse it hears.
fn neurons_and_sources(creature: &Value) -> BTreeMap<&str, ([&Value; 4], BTreeSet<[&str; 2]>)> {
    fn text<'a>(value: &'a Value, key: &str) -> &'a str {
        value[key].as_str().unwrap_or_default()
    }
    let neurons = creature["neurons"].as_array().unwrap().iter();
    let mut heard: BTreeMap<_, _> = neurons
        .map(|neuron| {
            let parts = ["type", "bias", "squash", "frozen"].map(|key| &neuron[key]);
            (text(neuron, "uuid"), (parts, BTreeSet::new()))
        })
        .collect();
    for synapse in creature["synapses"].as_array().unwrap() {
        let sources = &mut heard.get_mut(text(synapse, "toUUID")).unwrap().1;
        sources.insert([text(synapse, "fromUUID"), text(synapse, "type")]);
    }
    heard
}

/// Whether `child` has what `parent` froze as the parent has it, tags aside. Unless
/// `all`, a neuron or a synapse that the child does not have is no matter.
fn keeps_frozen(child: &Value, parent: &Value, all: bool) -> bool {
    let (hers, its) = (neurons_and_sources(parent), neurons_and_sources(child));
    let ends = |synapse: &Value| ["fromUUID", "toUUID", "type"].map(|key| synapse[key].clone());
    let synapses = child["synapses"].as_array().unwrap();
    let neurons_kept = hers
        .iter()
        .filter(|(_, ([_, _, _, frozen], _))| **frozen == true)
        .all(|(uuid, heard)| its.get(uuid).map_or(!all, |found| found == heard));
    let synapses_kept = parent["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|synapse| synapse["frozen"] == true)
        .all(|frozen| {
            let found = synapses.iter().find(|s| ends(s) == ends(frozen));
            found.map_or(!all, |found| found == frozen)
        });
    neurons_kept && synapses_kept
}

/// The recorded children are of a few draws. These are of many: whatever they
/// are, a child is whole, is no copy, and has what its parents froze.
#[test]
fn any_draws_make_a_whole_child_or_none() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    // xorshift64, so that a failure can be made again.
    let mut state = 4_482_u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let saved = |creature: &Creature| -> Value {
        serde_json::from_str(&creature.to_json().unwrap()).unwrap()
    };
    let (mut children, mut next_uuid) = (0, 0);
    for case in recorded["cases"].as_array().unwrap() {
        let options: BreedOptions = serde_json::from_value(case["options"].clone()).unwrap();
        let (mother, father) = (load(&case["mother"]), load(&case["father"]));
        for (mother, father) in [(&mother, &father), (&father, &mother)] {
            let parents = [saved(mother), saved(father)];
            for run in 0..20 {
                let context = format!("{}, run {run}", case["name"]);
                let mut fresh = || {
                    next_uuid += 1;
                    format!("new-{next_uuid}")
                };
                let child = mother
                    .breed(father, &options, &mut random, &mut fresh)
                    .unwrap_or_else(|error| panic!("{context}: {error}"));
                let Some(child) = child else { continue };
                children += 1;
                let child = saved(&child);
                // Loading refuses a synapse to nowhere and a second neuron of one name.
                let forward_only = child["forwardOnly"] == true;
                let whole = ValidateOptions {
                    forward_only,
                    ..ValidateOptions::default()
                };
                let reloaded = Creature::from_json(&child.to_string()).unwrap();
                reloaded
                    .validate(&whole)
                    .unwrap_or_else(|failure| panic!("{context}: {failure}"));
                for (parent, all) in parents.iter().zip([true, false]) {
                    assert_eq!(child["input"], parent["input"], "{context}");
                    assert_eq!(child["output"], parent["output"], "{context}");
                    assert!(keeps_frozen(&child, parent, all), "{context}: {child}");
                    let same = |key: &str| child[key] == parent[key];
                    assert!(!same("neurons") || !same("synapses"), "{context}: a copy");
                }
            }
        }
    }
    assert!(children > 1_200, "only {children} children");
}

/// `a` with each number as JavaScript has it: one kind, so 1 is 1.0.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| same(a, b)))
        }
        _ => a == b,
    }
}

/// `answer` with the weights that its child remembers in one order, as the order
/// says nothing.
fn sorted(mut answer: Value) -> Value {
    if let Some(Value::Array(rows)) = answer.pointer_mut("/creature/memetic/weights") {
        rows.sort_by_key(|row| (row["fromUUID"].to_string(), row["toUUID"].to_string()));
    }
    answer
}

/// Synapses go in and out as numbers without a change to the child, and the child
/// has the memetic record that NEAT-AI's TypeScript gave it.
#[test]
fn makes_the_recorded_children_from_numbers() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    for case in recorded["cases"].as_array().unwrap() {
        let parent = |key: &str| {
            let mut parent: Value =
                serde_json::from_str(&load(&case[key]).to_json().unwrap()).unwrap();
            let synapses = numbered(&mut parent);
            (parent, synapses)
        };
        let ((mother, hers), (father, his)) = (parent("mother"), parent("father"));
        let answers = |key: &str| case[key].as_array().unwrap().clone().into_iter();
        let (mut draws, mut uuids) = (answers("draws"), answers("uuids"));
        let answer = breed_json(
            &json!({ "mother": mother, "father": father, "options": case["options"] }).to_string(),
            &hers,
            &his,
            || Ok(draws.next().unwrap().as_f64().unwrap()),
            || Ok(uuids.next().unwrap().as_str().unwrap().to_owned()),
        );
        let mut expected = json!({ "ok": true });
        if let Some(child) = case["expected"].as_object() {
            expected["creature"] = child.clone().into();
        }
        let (answer, expected) = (sorted(whole(&answer)), sorted(expected));
        assert!(
            same(&answer, &expected),
            "{}:\n  made {answer}\n  not  {expected}",
            case["name"]
        );
    }
}

#[test]
fn numbers_that_are_no_synapse_are_refused() {
    let (mother, father) = same_placeholder();
    let request = json!({ "mother": mother, "father": father }).to_string();
    let message = |row: &[f64]| {
        let answer = breed_json(&request, row, &[], || unreachable!(), || unreachable!());
        let answer = whole(&answer);
        answer["failure"]["message"].as_str().unwrap().to_owned()
    };
    // Four neurons, so the last is 3.
    for row in [
        &[0.0, 1.0, 1.0][..],
        &[0.0, 4.0, 1.0, 0.0],
        &[-1.0, 1.0, 1.0, 0.0],
        &[0.5, 1.0, 1.0, 0.0],
        &[f64::NAN, 1.0, 1.0, 0.0],
        &[0.0, 1.0, 1.0, 4.0],
    ] {
        let expected = format!("MALFORMED_REQUEST: {row:?} is not a numbered synapse");
        assert_eq!(message(row), expected);
    }
    assert_eq!(
        message(&[2.0, 1.0, 1.0, 0.0]),
        "Recurrent synapse s->legacy-neuron-1 on a forward-only creature"
    );
    assert_eq!(
        message(&[0.0, 1.0, f64::INFINITY, 0.0]),
        "Synapse input-0->legacy-neuron-1: 'weight' must be a finite number, got inf"
    );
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

/// Where the neuron called `uuid` is, the inputs first.
fn position(creature: &Value, uuid: &Value) -> f64 {
    let inputs = creature["input"].as_u64().unwrap();
    let neurons = creature["neurons"].as_array().unwrap().iter();
    let names = neurons.map(|neuron| neuron["uuid"].clone());
    let mut names = (0..inputs)
        .map(|i| json!(format!("input-{i}")))
        .chain(names);
    names.position(|name| name == *uuid).unwrap() as f64
}

const ROLES: [&str; 4] = ["standard", "condition", "negative", "positive"];

/// Take the synapses out of `creature` that can be numbers.
fn numbered(creature: &mut Value) -> Vec<f64> {
    let synapses = creature["synapses"].take();
    let (plain, rest): (Vec<Value>, Vec<Value>) = synapses
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .partition(|synapse| synapse["tags"].is_null() && synapse["frozen"].is_null());
    creature["synapses"] = rest.into();
    let number = |synapse: &Value| {
        let role = ROLES
            .iter()
            .position(|role| synapse["type"] == *role)
            .unwrap_or(0);
        [
            position(creature, &synapse["fromUUID"]),
            position(creature, &synapse["toUUID"]),
            synapse["weight"].as_f64().unwrap(),
            role as f64,
        ]
    };
    plain.iter().flat_map(number).collect()
}

/// The response, with every synapse of the child in its place.
fn whole(answer: &BredChild) -> Value {
    let mut response: Value = serde_json::from_str(&answer.json).unwrap();
    let Some(child) = response.get_mut("creature") else {
        assert!(answer.synapses.is_empty());
        return response;
    };
    assert!(
        numbered(&mut child.clone()).is_empty(),
        "a plain synapse is not a number"
    );
    let inputs = child["input"].as_u64().unwrap() as usize;
    let name = |place: f64| match (place as usize).checked_sub(inputs) {
        Some(listed) => child["neurons"][listed]["uuid"].clone(),
        None => json!(format!("input-{place}")),
    };
    let mut synapses = child["synapses"].as_array().unwrap().clone();
    for row in answer.synapses.chunks(4) {
        let mut synapse = json!({ "fromUUID": name(row[0]), "toUUID": name(row[1]),
            "weight": row[2] });
        if row[3] > 0.0 {
            synapse["type"] = json!(ROLES[row[3] as usize]);
        }
        synapses.push(synapse);
    }
    let key = |synapse: &Value| {
        let role = ROLES.iter().position(|role| synapse["type"] == *role);
        let end = |key: &str| position(child, &synapse[key]) as usize;
        (end("fromUUID"), end("toUUID"), role)
    };
    synapses.sort_by_key(key);
    child["synapses"] = synapses.into();
    response
}

/// What `breed_json` answers when its callbacks give `draws` and `uuids` in turn,
/// and throw when these run out.
fn answer(mother: &Value, father: &Value, draws: &[f64], uuids: &[&str]) -> Value {
    let (mut draws, mut uuids) = (draws.iter(), uuids.iter());
    let response = breed_json(
        &json!({ "mother": mother, "father": father }).to_string(),
        &[],
        &[],
        || draws.next().copied().ok_or("no draw is left".to_owned()),
        || {
            let uuid = uuids.next().copied().map(str::to_owned);
            uuid.ok_or("no UUID is left".to_owned())
        },
    );
    whole(&response)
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
    let response = breed_json(
        &request.to_string(),
        &[],
        &[],
        || unreachable!(),
        || unreachable!(),
    );
    let response = whole(&response);
    assert_eq!(response["failure"]["malformed"], true, "{response}");
}
