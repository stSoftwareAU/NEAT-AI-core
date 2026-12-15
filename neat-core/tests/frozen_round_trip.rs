//! `frozen` marks on neurons and synapses survive a parse / write round trip
//! (Issue #964). Expected JSON is hand-written, never produced by the code
//! under test.

use neat_core::{creature_to_json, creature_to_json_pretty, parse_creature_json};
use serde_json::{Value, json};

fn creature_json(hidden: &str, edge_in: &str, edge_out: &str) -> String {
    format!(
        r#"{{
  "input": 1,
  "output": 1,
  "neurons": [
    {{"type": "hidden", "uuid": "h", "bias": 0.5, "squash": "IDENTITY"{hidden}}},
    {{"type": "output", "uuid": "output-0", "bias": 0.0, "squash": "IDENTITY"}}
  ],
  "synapses": [
    {{"fromUUID": "input-0", "toUUID": "h", "weight": 1.0{edge_in}}},
    {{"fromUUID": "h", "toUUID": "output-0", "weight": 2.0{edge_out}}}
  ]
}}"#
    )
}

fn written(json: &str) -> Value {
    let creature = parse_creature_json(json).expect("fixture parses");
    let out = creature_to_json(&creature).expect("fixture writes");
    let pretty = creature_to_json_pretty(&creature).expect("fixture writes pretty");
    let compact: Value = serde_json::from_str(&out).unwrap();
    let pretty: Value = serde_json::from_str(&pretty).unwrap();
    assert_eq!(compact, pretty, "compact and pretty writers must agree");
    compact
}

#[test]
fn frozen_true_round_trips_on_neuron_and_synapse() {
    let src = creature_json(r#", "frozen": true"#, r#", "frozen": true"#, "");
    let creature = parse_creature_json(&src).unwrap();
    assert_eq!(creature.neurons[0].frozen, Some(true));
    assert!(creature.neurons[0].is_frozen());
    assert_eq!(creature.synapses[0].frozen, Some(true));
    assert!(creature.synapses[0].is_frozen());
    assert_eq!(creature.neurons[1].frozen, None);
    assert!(!creature.neurons[1].is_frozen());
    assert!(!creature.synapses[1].is_frozen());

    let out = written(&src);
    assert_eq!(out["neurons"][0]["frozen"], json!(true));
    assert_eq!(out["synapses"][0]["frozen"], json!(true));
    assert!(out["neurons"][1].get("frozen").is_none());
    assert!(out["synapses"][1].get("frozen").is_none());
}

#[test]
fn explicit_false_round_trips_as_false() {
    let src = creature_json(
        r#", "frozen": false"#,
        r#", "frozen": false"#,
        r#", "frozen": false"#,
    );
    let creature = parse_creature_json(&src).unwrap();
    assert_eq!(creature.neurons[0].frozen, Some(false));
    assert!(!creature.neurons[0].is_frozen());
    assert_eq!(creature.synapses[1].frozen, Some(false));

    let out = written(&src);
    assert_eq!(out["neurons"][0]["frozen"], json!(false));
    assert_eq!(out["synapses"][0]["frozen"], json!(false));
    assert_eq!(out["synapses"][1]["frozen"], json!(false));
}

#[test]
fn absent_frozen_stays_absent_on_output() {
    let src = creature_json("", "", "");
    let creature = parse_creature_json(&src).unwrap();
    assert!(creature.neurons.iter().all(|n| n.frozen.is_none()));
    assert!(creature.synapses.iter().all(|s| s.frozen.is_none()));

    let out = written(&src);
    for n in out["neurons"].as_array().unwrap() {
        assert!(n.get("frozen").is_none(), "neuron gained a frozen key: {n}");
    }
    for s in out["synapses"].as_array().unwrap() {
        assert!(
            s.get("frozen").is_none(),
            "synapse gained a frozen key: {s}"
        );
    }
}

#[test]
fn non_boolean_frozen_is_refused() {
    let on_neuron = creature_json(r#", "frozen": 1"#, "", "");
    assert!(parse_creature_json(&on_neuron).is_err());
    let on_synapse = creature_json("", r#", "frozen": "true""#, "");
    assert!(parse_creature_json(&on_synapse).is_err());
}
