//! Compacting a whole creature answers what the JSON calls answer, with its tags
//! and its history (NEAT-AI#4491).

use neat_core::{
    CompactError, Creature, JsonValue, SynapseKey, SynapseType, compact_creature_json,
};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/compact_wasm_parity.json");

fn call(request: Value) -> Value {
    serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
}

fn load(creature: &Value) -> Creature {
    Creature::from_json(&creature.to_string()).unwrap()
}

/// Every recorded creature that loads, with a tag on all it is made of and a record.
fn creatures() -> Vec<Creature> {
    let records: Vec<Value> = serde_json::from_str(RECORDED).unwrap();
    let mut creatures = Vec::new();
    for record in records {
        let Ok(mut creature) = Creature::from_json(&record["request"]["creature"].to_string())
        else {
            continue;
        };
        creature.tags_mut().set("score", "-0.5");
        let structure = creature.structure().clone();
        for neuron in &structure.neurons {
            let tags = creature.neuron_tags_mut(&neuron.uuid).unwrap();
            tags.set(&format!("from {}", neuron.uuid), "neuron");
        }
        for synapse in &structure.synapses {
            let role = match synapse.synapse_type.as_deref() {
                Some("condition") => SynapseType::Condition,
                Some("positive") => SynapseType::Positive,
                Some("negative") => SynapseType::Negative,
                _ => SynapseType::Standard,
            };
            let (from, to) = (&synapse.from_uuid, &synapse.to_uuid);
            let tags = creature.synapse_tags_mut(from, to, role).unwrap();
            tags.set(&format!("from {from} {to}"), "synapse");
        }
        let biases: serde_json::Map<String, Value> = structure
            .neurons
            .iter()
            .map(|neuron| (neuron.uuid.clone(), json!(0.125)))
            .collect();
        let record = json!({"generation": 1, "score": -1.5, "biases": biases, "weights": []});
        creature.set_memetic(object(&record)).unwrap();
        creatures.push(creature);
    }
    creatures
}

fn object(record: &Value) -> neat_core::JsonObject {
    let record = JsonValue::parse(&record.to_string()).unwrap();
    record.as_object().unwrap().clone()
}

/// The creature of an answer, or nothing when the answer says nothing changed. The
/// JSON calls leave the creature's own tags to their caller.
fn answered(answer: &Value) -> Option<Creature> {
    assert_eq!(answer["ok"], true, "{answer}");
    (answer["outcome"] == "changed").then(|| {
        let mut creature = load(&answer["creature"]);
        creature.tags_mut().set("score", "-0.5");
        creature
    })
}

/// The same, with no record of past changes.
fn smaller_of(answer: &Value) -> Option<Value> {
    answered(answer).map(|mut creature| {
        creature.clear_memetic();
        wire(&creature)
    })
}

/// A creature with each list of tags in one order, since merging gives them none.
fn wire(creature: &Creature) -> Value {
    let mut wire: Value = serde_json::from_str(&creature.to_json().unwrap()).unwrap();
    for part in ["neurons", "synapses"] {
        for row in wire[part].as_array_mut().unwrap() {
            if let Some(tags) = row.get_mut("tags").and_then(Value::as_array_mut) {
                tags.sort_by_key(Value::to_string);
            }
        }
    }
    wire
}

fn json_of(creature: &Creature) -> Value {
    serde_json::from_str(&creature.to_json().unwrap()).unwrap()
}

#[test]
fn both_smaller_creatures_are_those_of_the_json_call() {
    let (mut safe, mut aggressive) = (0, 0);
    for creature in creatures() {
        let answer = call(json!({"mode": "variants", "creature": json_of(&creature)}));
        let smaller = creature.compact_variants(false, || false);
        if answer["ok"] != true {
            assert!(smaller.is_err(), "{answer}");
            continue;
        }
        let smaller = smaller.unwrap();
        assert_eq!(smaller.safe.as_ref().map(wire), smaller_of(&answer["safe"]));
        safe += usize::from(smaller.safe.is_some());
        match smaller.aggressive {
            Ok(smaller) => {
                assert_eq!(
                    smaller.as_ref().map(wire),
                    smaller_of(&answer["aggressive"])
                );
                aggressive += usize::from(smaller.is_some());
            }
            Err(_) => assert_eq!(answer["aggressive"]["ok"], false),
        }
    }
    assert!(safe > 10, "{safe} safe creatures");
    assert!(aggressive > 10, "{aggressive} aggressive creatures");
}

#[test]
fn a_stop_ends_compaction_and_leaves_a_safe_creature_that_was_ready() {
    let creature = creatures()
        .into_iter()
        .find(|creature| {
            let smaller = creature.compact_variants(false, || false);
            smaller.is_ok_and(|smaller| smaller.safe.is_some())
        })
        .unwrap();
    let whole = creature.compact_variants(false, || false).unwrap();

    let stopped = creature.compact_variants(false, || true);
    assert!(matches!(
        stopped,
        Err(CompactError::DeadlineExceeded { .. })
    ));

    // Let one more question pass each time, until the safe creature is ready.
    let half = (1..)
        .find_map(|questions| {
            let mut left = questions;
            let expired = || {
                left -= 1;
                left < 0
            };
            creature.compact_variants(false, expired).ok()
        })
        .unwrap();
    assert_eq!(half.safe, whole.safe);
    assert!(matches!(
        half.aggressive,
        Err(CompactError::DeadlineExceeded { .. })
    ));
}

#[test]
fn zero_weights_go_as_in_the_json_call() {
    let mut changed = 0;
    for mut creature in creatures() {
        let Some(first) = creature.structure().synapses.first().cloned() else {
            continue;
        };
        if first.synapse_type.is_some() {
            continue;
        }
        let (from, to) = (first.from_uuid, first.to_uuid);
        creature
            .set_weight(&from, &to, SynapseType::Standard, 0.0)
            .unwrap();
        for probed in [false, true] {
            let mut finished = creature.clone();
            let probe = SynapseKey {
                from_uuid: from.clone(),
                to_uuid: to.clone(),
                role: SynapseType::Standard,
            };
            let wire_probe = json!({"fromUUID": from, "toUUID": to});
            let answer = call(json!({
                "mode": "exactZero",
                "creature": json_of(&creature),
                "probeSynapses": if probed { vec![wire_probe] } else { vec![] },
            }));
            let probes = if probed { vec![probe] } else { vec![] };
            let Ok(did) = finished.drop_zero_weights(&probes) else {
                assert_eq!(answer["ok"], false);
                assert_eq!(finished, creature);
                continue;
            };
            assert_eq!(
                did.then(|| wire(&finished)),
                answered(&answer).as_ref().map(wire)
            );
            assert!(finished.memetic().is_some());
            changed += usize::from(did);
        }
    }
    assert!(changed > 10, "{changed} creatures changed");
}

#[test]
fn a_record_from_elsewhere_keeps_only_what_the_creature_has() {
    let mut creature = load(&json!({
        "input": 1, "output": 1,
        "neurons": [{"type": "output", "uuid": "output-0", "bias": 0.5, "squash": "TANH"}],
        "synapses": [{"fromUUID": "input-0", "toUUID": "output-0", "weight": 1}],
    }));
    let row = |from: &str| json!({"fromUUID": from, "toUUID": "output-0", "weight": 0.25});
    let of = |biases: Value, weights: Vec<Value>| json!({"generation": 2, "score": -1.5, "biases": biases, "weights": weights});
    let mut record = of(
        json!({"output-0": 0.1, "gone": 3}),
        vec![row("input-0"), row("gone")],
    );
    record["ancestry"] = json!([of(json!({"gone": 1}), vec![row("gone")])]);
    creature.set_memetic(object(&record)).unwrap();

    let mut kept = of(json!({"output-0": 0.1}), vec![row("input-0")]);
    kept["ancestry"] = json!([of(json!({}), vec![])]);
    let held = Value::Object(creature.memetic().unwrap().to_serde());
    assert_eq!(held, json!(kept));

    let before = creature.clone();
    let unreadable = object(&json!({"generation": 1, "score": -1, "biases": 3, "weights": []}));
    assert_eq!(
        creature.set_memetic(unreadable).unwrap_err().reason,
        "MEMETIC"
    );
    assert_eq!(creature, before);
}
