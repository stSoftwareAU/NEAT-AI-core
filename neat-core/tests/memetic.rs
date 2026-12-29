//! A creature remembers its changes as it did in NEAT-AI's TypeScript, in the
//! library and in the calls that breed, mutate and restore (NEAT-AI#4490).

use neat_core::{
    BredChild, Creature, JsonValue, breed_json, memetic_history_json, memetic_momentum,
    mutate_turn_json, next_ancestry, restore_memetic_json,
};
use serde_json::{Value, json};

const REMEMBERED: &str = include_str!("fixtures/memetic/remembered.json");
const RESTORED: &str = include_str!("fixtures/memetic/restored.json");
const HISTORY: &str = include_str!("fixtures/memetic/history.json");

fn cases(text: &str) -> Vec<Value> {
    serde_json::from_str(text).unwrap()
}

fn creature(json: &Value) -> Creature {
    Creature::from_json(&json.to_string()).unwrap()
}

fn record(json: &Value) -> neat_core::JsonObject {
    let record = JsonValue::parse(&json.to_string()).unwrap();
    record.as_object().unwrap().clone()
}

/// A record with its weights grouped by source, as TypeScript's was: only within a
/// source does the order say anything.
fn grouped(mut record: Value) -> Value {
    if let Some(rows) = record["weights"].as_array_mut() {
        rows.sort_by_key(|row| row["fromUUID"].as_str().unwrap().to_owned());
    }
    if let Some(ancestors) = record.get_mut("ancestry").and_then(Value::as_array_mut) {
        for ancestor in ancestors {
            *ancestor = grouped(ancestor.take());
        }
    }
    record
}

fn memetic(creature: &Creature) -> Value {
    let record = creature.memetic();
    record.map_or(Value::Null, |record| {
        grouped(Value::Object(record.to_serde()))
    })
}

fn expected(case: &Value, key: &str) -> Value {
    case.get(key)
        .map_or(Value::Null, |record| grouped(record.clone()))
}

#[test]
fn a_creature_takes_up_and_starts_the_records_typescript_did() {
    for (index, case) in cases(REMEMBERED).iter().enumerate() {
        let label = format!("case {index}\n{case}");
        let parent = creature(&case["parent"]);
        let before = parent.to_json().unwrap();

        let mut child = creature(&case["child"]);
        let took = child.inherit_memetic(&parent);
        assert_eq!(took, case.get("inherited").is_some(), "{label}");
        assert_eq!(memetic(&child), expected(case, "inherited"), "{label}");

        let mut child = creature(&case["child"]);
        if let Some(score) = case["score"].as_f64() {
            let started = child.start_memetic(&parent, score);
            assert_eq!(started, case.get("first").is_some(), "{label}");
        }
        assert_eq!(memetic(&child), expected(case, "first"), "{label}");
        assert_eq!(parent.to_json().unwrap(), before, "{label}");
    }
}

#[test]
fn a_creature_that_has_nothing_to_take_up_keeps_its_own_record() {
    let case = &cases(REMEMBERED)[0];
    let mut child = creature(&case["parent"]);
    let stranger = creature(&json!({
        "input": 1, "output": 1,
        "neurons": [{ "type": "output", "uuid": "output-0", "bias": 0, "squash": "COSINE" }],
        "synapses": [{ "fromUUID": "input-0", "toUUID": "output-0", "weight": 1 }],
        "memetic": { "generation": 1, "score": 1, "biases": {}, "weights": [] },
    }));
    let own = memetic(&child);
    assert!(!child.inherit_memetic(&stranger));
    assert!(!child.start_memetic(&stranger, 0.5));
    assert_eq!(memetic(&child), own);
}

#[test]
fn a_record_puts_back_the_creature_typescript_did() {
    for (index, case) in cases(RESTORED).iter().enumerate() {
        let label = format!("case {index}\n{case}");
        let source = creature(&case["creature"]);
        let before = source.to_json().unwrap();
        let restored = source
            .restored(&record(&case["record"]), case["score"].as_f64())
            .unwrap();
        let got = restored.map_or(Value::Null, |creature| {
            serde_json::from_str(&creature.to_json().unwrap()).unwrap()
        });
        assert_eq!(whole(got), whole(case["restored"].clone()), "{label}");
        assert_eq!(source.to_json().unwrap(), before, "{label}");

        let request = json!({
            "creature": case["creature"], "score": case["score"], "record": case["record"],
        });
        let response: Value =
            serde_json::from_str(&restore_memetic_json(&request.to_string())).unwrap();
        assert_eq!(response["ok"], true, "{response} {label}");
        let answered = response.get("creature").cloned().unwrap_or_default();
        assert_eq!(whole(answered), whole(case["restored"].clone()), "{label}");
    }
}

/// A saved creature, with its record [`grouped`].
fn whole(mut creature: Value) -> Value {
    if let Some(record) = creature.get_mut("memetic") {
        *record = grouped(record.take());
    }
    creature
}

/// One hidden neuron, and a synapse past it that `skip` may leave out.
fn small(skip: bool, forward_only: bool) -> Value {
    let mut creature = json!({
        "input": 1, "output": 1, "forwardOnly": forward_only,
        "neurons": [
            { "type": "hidden", "uuid": "h-0", "bias": 0.1, "squash": "TANH" },
            { "type": "output", "uuid": "output-0", "bias": 0.2, "squash": "IDENTITY" },
        ],
        "synapses": [
            { "fromUUID": "input-0", "toUUID": "h-0", "weight": 0.3 },
            { "fromUUID": "h-0", "toUUID": "output-0", "weight": 0.4 },
        ],
    });
    if skip {
        let row = json!({ "fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5 });
        creature["synapses"].as_array_mut().unwrap().push(row);
    }
    creature
}

fn weights(rows: &[(&str, &str, f64)]) -> Value {
    let row = |(from, to, weight): &(&str, &str, f64)| json!({ "fromUUID": from, "toUUID": to, "weight": weight });
    rows.iter().map(row).collect()
}

#[test]
fn a_synapse_that_was_lost_comes_back_with_the_last_weight_recorded() {
    let source = creature(&small(false, true));
    let rows = [("input-0", "output-0", 0.6), ("input-0", "output-0", 0.7)];
    let memory = json!({ "generation": 2, "score": 0.5, "biases": {}, "weights": weights(&rows) });
    let restored = source.restored(&record(&memory), None).unwrap().unwrap();
    let synapses = &restored.structure().synapses;
    let back = synapses
        .iter()
        .find(|s| s.from_uuid == "input-0" && s.to_uuid == "output-0");
    assert_eq!(back.unwrap().weight, 0.7);
    assert!(synapses.is_sorted_by_key(|s| s.from_uuid != "input-0"));
    assert_eq!(restored.tags().get("restored"), Some("2"));
    assert_eq!(source.structure().synapses.len(), 2);
}

#[test]
fn a_record_that_cannot_be_put_back_says_why() {
    let memory = |change: &dyn Fn(&mut Value)| {
        let mut record = json!({ "generation": 2, "score": 0.5, "biases": {}, "weights": [] });
        change(&mut record);
        json!({ "creature": small(false, true), "record": record }).to_string()
    };
    let refusal = |request: &str| {
        let response: Value = serde_json::from_str(&restore_memetic_json(request)).unwrap();
        assert_eq!(response["ok"], false, "{response}");
        let failure = &response["failure"];
        let text = |key: &str| failure[key].as_str().unwrap().to_owned();
        (text("class"), text("message"))
    };
    for (key, value) in [
        ("generation", json!(null)),
        ("score", json!("good")),
        ("biases", json!({ "h-0": null })),
        (
            "weights",
            json!([{ "fromUUID": "input-0", "toUUID": "h-0", "weight": null }]),
        ),
    ] {
        let (class, message) = refusal(&memory(&|record| record[key] = value.clone()));
        assert_eq!(class, "AssertionError", "{key}");
        assert!(message.ends_with("must be a number"), "{key}: {message}");
    }
    let backward = weights(&[("output-0", "h-0", 1.0)]);
    let (class, message) = refusal(&memory(&|record| record["weights"] = backward.clone()));
    assert_eq!(class, "TopologyError");
    assert!(message.contains("backward connection"), "{message}");
    for request in ["{", r#"{"creature":{},"record":{}}"#] {
        refusal(request);
    }
    let mut request: Value = serde_json::from_str(&memory(&|_| {})).unwrap();
    request["record"] = json!([]);
    let (_, message) = refusal(&request.to_string());
    assert_eq!(message, "A memetic record must be an object");
}

#[test]
fn a_records_history_is_read_as_typescript_did() {
    for (index, case) in cases(HISTORY).iter().enumerate() {
        let label = format!("case {index}\n{case}");
        let text = memetic_history_json(&case["record"].to_string());
        let got: Value = serde_json::from_str(&text).unwrap();
        let ancestry = case.get("ancestry").cloned().unwrap_or_else(|| json!([]));
        let rows = |of: &Value| {
            let mut rows = of["weights"].as_array().unwrap().clone();
            rows.sort_by_key(|row| (row["fromUUID"].to_string(), row["toUUID"].to_string()));
            normal(Value::Array(rows))
        };
        assert_eq!(got["ok"], true, "{label}");
        assert_eq!(
            normal(got["biases"].clone()),
            normal(case["biases"].clone()),
            "{label}"
        );
        assert_eq!(rows(&got), rows(case), "{label}");
        assert_eq!(normal(got["ancestry"].clone()), normal(ancestry), "{label}");
    }
}

/// `value` with every number as an `f64`, so that 1 is 1.0.
fn normal(value: Value) -> Value {
    match value {
        Value::Number(number) => json!(number.as_f64().unwrap()),
        Value::Array(items) => items.into_iter().map(normal).collect(),
        Value::Object(fields) => {
            let fields = fields.into_iter();
            Value::Object(fields.map(|(key, value)| (key, normal(value))).collect())
        }
        other => other,
    }
}

#[test]
fn a_record_that_holds_nothing_has_no_history() {
    let empty = record(&json!({}));
    let momentum = memetic_momentum(&empty);
    assert!(momentum.biases.is_empty() && momentum.weights.is_empty());
    assert!(next_ancestry(&empty).is_empty());
    for (text, message) in [("[]", "must be an object"), ("{", "EOF")] {
        let response: Value = serde_json::from_str(&memetic_history_json(text)).unwrap();
        assert_eq!(response["ok"], false);
        let said = response["failure"]["message"].as_str().unwrap();
        assert!(said.contains(message), "{said}");
    }
}

/// The record of the child that `request`'s parents have, with neurons from both.
fn bred(request: &Value) -> Value {
    let mut draw = 0.1;
    let BredChild { json, .. } = breed_json(
        &request.to_string(),
        &[],
        &[],
        || {
            draw = 1.0 - draw;
            Ok(draw)
        },
        || Ok("11111111-1111-4111-8111-111111111111".to_owned()),
    );
    let response: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(response["ok"], true, "{response}");
    let child = response.get("creature").expect("a child");
    child.get("memetic").cloned().unwrap_or_default()
}

/// Two parents that are one creature but for a bias and a weight.
fn parents() -> (Value, Value) {
    let (mother, mut father) = (small(true, true), small(true, true));
    father["neurons"][0]["bias"] = json!(-0.7);
    father["synapses"][1]["weight"] = json!(-0.8);
    (mother, father)
}

#[test]
fn a_child_remembers_what_its_mother_was() {
    let (mother, father) = parents();
    let mut request = json!({ "mother": mother, "father": father });
    assert_eq!(bred(&request), Value::Null, "without a score");
    request["motherScore"] = json!(0.25);
    let first = bred(&request);
    assert_eq!(first["generation"].as_f64(), Some(0.0));
    assert_eq!(first["score"].as_f64(), Some(0.25));
    let changes =
        first["biases"].as_object().unwrap().len() + first["weights"].as_array().unwrap().len();
    assert_eq!(changes, 1, "{first}");
}

#[test]
fn a_child_inherits_from_its_mother_before_its_father() {
    let (mut mother, mut father) = parents();
    let memory = |generation: u32| json!({ "generation": generation, "score": 0.1, "biases": { "output-0": 9 }, "weights": [] });
    father["memetic"] = memory(7);
    let request = |mother: &Value, father: &Value| json!({ "mother": mother, "father": father, "motherScore": 0.25 });
    let got = bred(&request(&mother, &father));
    assert_eq!(got["generation"].as_f64(), Some(7.0), "{got}");
    assert_eq!(got["biases"]["output-0"].as_f64(), Some(9.0), "{got}");
    mother["memetic"] = memory(3);
    let got = bred(&request(&mother, &father));
    assert_eq!(got["generation"].as_f64(), Some(3.0), "{got}");
}

/// What a turn of one mutation leaves of `creature`'s record.
fn mutated(creature: &Value, operator: &str, remember: Option<Value>) -> Value {
    let mut request = json!({ "creature": creature, "mutations": [{ "operator": operator }] });
    if let Some(remember) = remember {
        request["remember"] = remember;
    }
    let mut draw = 0.1;
    let response = mutate_turn_json(&request.to_string(), || {
        draw = (draw + 0.37) % 1.0;
        Ok(draw)
    });
    let response: Value = serde_json::from_str(&response).unwrap();
    assert_eq!(response["ok"], true, "{response}");
    let creature = response.get("creature").expect("a change");
    creature.get("memetic").cloned().unwrap_or_default()
}

#[test]
fn a_mutated_creature_remembers_only_when_asked_to() {
    let mut creature = small(true, true);
    assert_eq!(mutated(&creature, "MOD_BIAS", None), Value::Null);
    assert_eq!(mutated(&creature, "MOD_BIAS", Some(json!({}))), Value::Null);
    let first = mutated(&creature, "MOD_BIAS", Some(json!({ "score": 0.25 })));
    assert_eq!(first["score"].as_f64(), Some(0.25));
    assert_eq!(first["biases"].as_object().unwrap().len(), 1, "{first}");

    let memory = json!({ "generation": 4, "score": 0.1, "biases": {}, "weights": [] });
    creature["memetic"] = memory;
    assert_eq!(mutated(&creature, "MOD_BIAS", None), Value::Null);
    let kept = mutated(&creature, "MOD_BIAS", Some(json!({ "score": 0.25 })));
    assert_eq!(kept["generation"].as_f64(), Some(4.0));
    assert_eq!(kept["biases"].as_object().unwrap().len(), 1, "{kept}");
    let other = mutated(&creature, "ADD_NODE", Some(json!({ "score": 0.25 })));
    assert_eq!(other, Value::Null, "another shape");
}

#[test]
fn a_creature_that_reading_put_right_remembers_nothing() {
    let mut creature = small(true, true);
    creature["neurons"][1]["bias"] = json!(1e300);
    let got = mutated(&creature, "MOD_WEIGHT", Some(json!({ "score": 0.25 })));
    assert_eq!(got, Value::Null);
}
