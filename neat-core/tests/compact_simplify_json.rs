//! Simplify uses the same JSON transport as compaction.
use neat_core::compact_creature_json;
use serde_json::{Value, json};
fn request() -> Value {
    json!({"mode":"simplify","selectionDraw":0.5,"creature":{
        "input":1,"output":1,"neurons":[{"type":"output","uuid":"output-0","bias":0.25,"squash":"COMPLEMENT"}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":2.0}]}})
}
fn call(request: Value) -> Value {
    serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap()
}
#[test]
fn simplify_json_preserves_complement_output_semantics() {
    let response = call(request());
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["outcome"], "changed");
    assert_eq!(response["creature"]["neurons"][0]["squash"], "IDENTITY");
    assert_eq!(response["creature"]["neurons"][0]["bias"], 0.75);
    assert_eq!(response["creature"]["synapses"][0]["weight"], -2.0);
    assert_eq!(response["provenance"]["mode"], "simplify");
}
#[test]
fn simplify_json_refuses_invalid_selection_and_foreign_mode_options() {
    for key in ["weightThreshold", "traceDependent", "mcmc"] {
        let mut req = request();
        req[key] = json!(null);
        // Explicit non-null incompatible options must not be silently ignored.
        req[key] = if key == "weightThreshold" {
            json!(0.01)
        } else {
            json!({})
        };
        assert_eq!(call(req)["ok"], false, "{key}");
    }
    for draw in [-0.1, 1.0, 1.5] {
        let mut req = request();
        req["selectionDraw"] = json!(draw);
        assert_eq!(call(req)["ok"], false);
    }
}
#[test]
fn simplify_json_noop_keeps_the_original_creature() {
    let mut req = request();
    req["creature"]["neurons"][0]["squash"] = json!("IDENTITY");
    let response = call(req.clone());
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["outcome"], "noOp");
    assert_eq!(response["creature"]["neurons"], req["creature"]["neurons"]);
    assert_eq!(
        response["creature"]["synapses"],
        req["creature"]["synapses"]
    );
}
