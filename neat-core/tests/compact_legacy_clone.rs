//! Original export-clone boundaries, not a native cloning/parity implementation.
use serde_json::{Value, json};

fn without_handles(graph: &Value) -> Value {
    let mut graph = graph.clone();
    for n in graph["neurons"].as_array_mut().unwrap() {
        n.as_object_mut().unwrap().remove("id");
    }
    for s in graph["synapses"].as_array_mut().unwrap() {
        s.as_object_mut().unwrap().remove("fromId");
        s.as_object_mut().unwrap().remove("toId");
    }
    graph
}

#[test]
fn original_export_clone_captures_preserve_mutation_isolation_and_absence() {
    let records: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/compact_legacy_clone.json"
        ))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(records.len(), 2);
    let full_input = json!({
        "neurons":[
            {"uuid":"hidden-0","type":"hidden","squash":"IDENTITY","bias":0.25,
             "tags":[{"name":"origin","value":"test"}]},
            {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0}
        ],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"hidden-0","weight":0.7,
             "tags":[{"name":"kind","value":"excitatory"}]},
            {"fromUUID":"hidden-0","toUUID":"output-0","weight":-1.5}
        ],
        "input":1,"output":1,"forwardOnly":true,"semanticVersion":"4.0.0",
        "tags":[{"name":"species","value":"alpha"}]
    });
    let minimal_input = json!({
        "neurons":[{"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0}],
        "synapses":[{"fromUUID":"input-0","toUUID":"output-0","weight":1}],
        "input":1,"output":1
    });
    for (name, input, test_name) in [
        (
            "mutation_isolation",
            full_input,
            "cloneCreatureExport: produces a deep-enough copy that mutation is isolated",
        ),
        (
            "minimal_absence",
            minimal_input,
            "cloneCreatureExport: minimal input (no optional fields) round-trips cleanly",
        ),
    ] {
        let found: Vec<_> = records.iter().filter(|c| c["name"] == name).collect();
        assert_eq!(found.len(), 1, "missing or duplicate {name}");
        let c = found[0];
        assert_eq!(c["revision"], "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab");
        assert_eq!(c["test"], "test/compact/CloneCreatureExport.ts");
        assert_eq!(c["testName"], test_name);
        assert_eq!(c["operation"], "cloneCreatureExport");
        assert_eq!(c["preparation"], "normaliseCreatureExport(input)");
        assert_eq!(c["input"], input);
        let before = &c["sourceBefore"];
        assert_eq!(without_handles(before), input);
        assert_eq!(c["cloneBefore"], *before);
        assert_eq!(c["sourceAfter"], *before);
        let mut clone_after = before.clone();
        if name == "mutation_isolation" {
            // These are live JS identity comparisons, recorded before JSON erases identity.
            assert_eq!(
                c["fresh"],
                json!({
                    "neurons":true,"synapses":true,"neuronObjects":[true,true],
                    "synapseObjects":[true,true],"neuronTags":true,"synapseTags":true
                })
            );
            clone_after["neurons"][0]["bias"] = json!(999);
            clone_after["synapses"][0]["weight"] = json!(999);
            clone_after["neurons"][0]["tags"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"added","value":"on-clone"}));
            assert!(c.get("undefinedOptionalFields").is_none());
        } else {
            assert!(c.get("fresh").is_none());
            assert_eq!(
                c["undefinedOptionalFields"],
                json!({
                    "forwardOnly":true,"semanticVersion":true,"memetic":true,"tags":true
                })
            );
        }
        assert_eq!(c["cloneAfter"], clone_after);
        let neurons = before["neurons"].as_array().unwrap();
        let ids: std::collections::BTreeSet<_> = neurons
            .iter()
            .map(|n| n["id"].as_i64().expect("canonical signed neuron handle"))
            .collect();
        assert_eq!(ids.len(), neurons.len());
        assert!(!ids.contains(&0));
        for edge in before["synapses"].as_array().unwrap() {
            for (uuid, id) in [("fromUUID", "fromId"), ("toUUID", "toId")] {
                let expected = if edge[uuid] == "input-0" {
                    json!(0)
                } else {
                    neurons.iter().find(|n| n["uuid"] == edge[uuid]).unwrap()["id"].clone()
                };
                assert_eq!(edge[id], expected);
            }
        }
    }
}
