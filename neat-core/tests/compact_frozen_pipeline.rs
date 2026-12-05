//! Frozen eligibility must survive the whole canonical pipeline, including cleanup.
//! Fixture: NEAT-AI test/compact/ConstantMerge.ts, frozen constant/edge regression.
use neat_core::compact_creature_json;
use serde_json::{Value, json};

fn frozen_constants() -> Value {
    json!({"input":1,"output":1,"semanticVersion":"4.0.0","forwardOnly":true,
      "neurons":[
        {"type":"constant","uuid":"const-frozen","bias":0.5,"frozen":true},
        {"type":"constant","uuid":"const-locked-edge","bias":0.75},
        {"type":"hidden","uuid":"if-neuron","squash":"IF","bias":0.0},
        {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0.0}],
      "synapses":[
        {"fromUUID":"input-0","toUUID":"if-neuron","weight":1.0,"type":"condition"},
        {"fromUUID":"const-frozen","toUUID":"if-neuron","weight":0.6,"type":"positive"},
        {"fromUUID":"const-locked-edge","toUUID":"if-neuron","weight":0.3,"type":"negative","frozen":true},
        {"fromUUID":"if-neuron","toUUID":"output-0","weight":1.0}]})
}
fn run(creature: Value, mode: &str) -> Value {
    let request = json!({"mode":mode,"creature":creature});
    let response: Value =
        serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
    assert_eq!(response["ok"], true, "{response}");
    response
}
fn neuron<'a>(creature: &'a Value, uuid: &str) -> &'a Value {
    creature["neurons"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["uuid"] == uuid)
        .unwrap_or_else(|| panic!("missing frozen neuron {uuid}: {creature}"))
}
fn edge<'a>(creature: &'a Value, from: &str, to: &str, role: &str) -> &'a Value {
    creature["synapses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["fromUUID"] == from && s["toUUID"] == to && s["type"] == role)
        .unwrap_or_else(|| panic!("missing protected edge {from}->{to}/{role}: {creature}"))
}
fn unchanged_frozen_constants(result: &Value) {
    assert_eq!(neuron(result, "const-frozen")["bias"], 0.5);
    assert_eq!(neuron(result, "const-locked-edge")["bias"], 0.75);
    assert_eq!(
        edge(result, "const-frozen", "if-neuron", "positive")["weight"],
        0.6
    );
    assert_eq!(
        edge(result, "const-locked-edge", "if-neuron", "negative")["weight"],
        0.3
    );
    assert_eq!(neuron(result, "const-frozen")["frozen"], true);
    assert_eq!(
        edge(result, "const-locked-edge", "if-neuron", "negative")["frozen"],
        true
    );
}
#[test]
fn safe_compaction_preserves_frozen_constants_through_final_cleanup() {
    unchanged_frozen_constants(&run(frozen_constants(), "safe")["creature"]);
}
#[test]
fn post_prune_cleanup_preserves_frozen_constant_and_edge_values() {
    unchanged_frozen_constants(&run(frozen_constants(), "postPrune")["creature"]);
}
#[test]
fn frozen_constants_do_not_disable_unrelated_safe_rewrites() {
    let mut creature = frozen_constants();
    creature["neurons"].as_array_mut().unwrap().insert(
        3,
        json!({"type":"hidden","uuid":"complement","squash":"COMPLEMENT","bias":0.0}),
    );
    creature["synapses"].as_array_mut().unwrap().extend([
        json!({"fromUUID":"input-0","toUUID":"complement","weight":1.0}),
        json!({"fromUUID":"complement","toUUID":"output-0","weight":1.0}),
    ]);
    let response = run(creature, "safe");
    let result = &response["creature"];
    unchanged_frozen_constants(result);
    assert_eq!(response["outcome"], "changed");
    assert!(
        !result["neurons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["uuid"] == "complement")
    );
    assert_eq!(neuron(result, "output-0")["bias"], 1.0);
}

#[test]
fn frozen_consumer_keeps_its_constant_inputs_unmodified() {
    let mut creature = frozen_constants();
    creature["neurons"][0]
        .as_object_mut()
        .unwrap()
        .remove("frozen");
    creature["synapses"][2]
        .as_object_mut()
        .unwrap()
        .remove("frozen");
    creature["neurons"][2]["frozen"] = json!(true);
    for mode in ["safe", "postPrune"] {
        let response = run(creature.clone(), mode);
        let result = &response["creature"];
        assert_eq!(neuron(result, "if-neuron")["frozen"], true);
        assert_eq!(neuron(result, "const-frozen")["bias"], 0.5);
        assert_eq!(neuron(result, "const-locked-edge")["bias"], 0.75);
        assert_eq!(
            edge(result, "const-frozen", "if-neuron", "positive")["weight"],
            0.6
        );
        assert_eq!(
            edge(result, "const-locked-edge", "if-neuron", "negative")["weight"],
            0.3
        );
    }
}

#[test]
fn cleanup_constant_budget_does_not_merge_frozen_constants() {
    let constants: Vec<Value> = (0..4)
        .map(|i| json!({"type":"constant","uuid":format!("frozen-{i}"),"bias":1.0,"frozen":true}))
        .collect();
    let mut neurons = constants.clone();
    neurons.push(json!({"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}));
    let synapses: Vec<Value> = (0..4)
        .map(
            |i| json!({"fromUUID":format!("frozen-{i}"),"toUUID":"output-0","weight":(i+1) as f64}),
        )
        .collect();
    let creature = json!({"input":1,"output":1,"forwardOnly":true,"semanticVersion":"4.0.0","neurons":neurons,"synapses":synapses});
    for mode in ["safe", "postPrune"] {
        let response = run(creature.clone(), mode);
        let result = &response["creature"];
        for original in &constants {
            assert_eq!(neuron(result, original["uuid"].as_str().unwrap()), original);
        }
        assert_eq!(result["synapses"], creature["synapses"]);
    }
}

#[test]
fn cleanup_role_normalisation_preserves_frozen_without_tags() {
    let creature = json!({"input":1,"output":1,"neurons":[
      {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0.0}],
      "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":2.0,
        "type":"standard","frozen":true}]});
    let response = run(creature, "postPrune");
    let edge = &response["creature"]["synapses"][0];
    assert!(edge.get("type").is_none());
    assert_eq!(edge["frozen"], true, "{response}");
}
