//! JSON contracts for narrow legacy cleanup operations and metadata lifecycle.

use neat_core::compact_creature_json;
use serde_json::{Value, json};
fn input() -> Value {
    json!({"input":1,"output":1,"neurons":[
 {"type":"hidden","uuid":"h","bias":-0.58,"squash":"IDENTITY","frozen":true,"tags":[{"name":"kept","value":"yes"}]},
 {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"}],"synapses":[{"fromUUID":"h","toUUID":"output-0","weight":1.5}]})
}
/// The same fixture with `h` not frozen: the operations are graded here.
fn unfrozen() -> Value {
    let mut creature = input();
    creature["neurons"][0]
        .as_object_mut()
        .unwrap()
        .remove("frozen");
    creature
}
fn call(req: Value) -> Value {
    serde_json::from_str(&compact_creature_json(&req.to_string())).unwrap()
}
#[test]
fn cleanup_orphans_json_preserves_uuid_tags_f64_and_reports_conversion() {
    let response = call(json!({"mode":"cleanupOrphans","creature":unfrozen()}));
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["removed"], 0);
    assert_eq!(response["converted"], 1);
    assert!(response["creature"]["neurons"][0].get("frozen").is_none());
    assert_eq!(response["creature"]["neurons"][0]["uuid"], "h");
    assert_eq!(response["creature"]["neurons"][0]["type"], "constant");
    assert_eq!(response["creature"]["neurons"][0]["bias"], -0.58);
    assert_eq!(
        response["creature"]["neurons"][0]["tags"],
        unfrozen()["neurons"][0]["tags"]
    );
    assert_eq!(response["creature"]["synapses"], input()["synapses"]);
}
#[test]
fn remove_hidden_json_does_not_compensate_output_or_repair_missing_inbound() {
    let response = call(json!({"mode":"removeHidden","neuronUUID":"h","creature":unfrozen()}));
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["creature"]["neurons"].as_array().unwrap().len(), 1);
    assert_eq!(response["creature"]["neurons"][0], input()["neurons"][1]);
    assert_eq!(response["creature"]["synapses"], json!([]));
}
#[test]
fn narrow_cleanup_refuses_to_convert_or_remove_a_frozen_neuron() {
    for request in [
        json!({"mode":"cleanupOrphans","creature":input()}),
        json!({"mode":"removeHidden","neuronUUID":"h","creature":input()}),
    ] {
        let response = call(request);
        assert_eq!(response["ok"], false, "{response}");
        assert_eq!(
            response["failure"]["reason"], "FROZEN_TOPOLOGY",
            "{response}"
        );
    }
}
#[test]
fn narrow_cleanup_rejects_foreign_mode_parameters_and_interface_removal() {
    assert_eq!(
        call(json!({"mode":"removeHidden","neuronUUID":"output-0","creature":input()}))["ok"],
        false
    );
    assert_eq!(
        call(json!({"mode":"removeHidden","creature":input()}))["ok"],
        false
    );
    assert_eq!(
        call(json!({"mode":"cleanupOrphans","neuronUUID":"h","creature":input()}))["ok"],
        false
    );
    assert_eq!(
        call(json!({"mode":"cleanupOrphans","weightThreshold":0.01,"creature":input()}))["ok"],
        false
    );
}
