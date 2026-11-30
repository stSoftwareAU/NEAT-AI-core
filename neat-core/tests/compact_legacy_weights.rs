//! Original large-weight helper boundaries; capture integrity, not native parity.
use serde_json::{Value, json};

fn wire(graph: &Value) -> Value {
    let mut graph = graph.clone();
    for neuron in graph["neurons"].as_array_mut().unwrap() {
        neuron.as_object_mut().unwrap().remove("id");
    }
    for edge in graph["synapses"].as_array_mut().unwrap() {
        edge.as_object_mut().unwrap().remove("fromId");
        edge.as_object_mut().unwrap().remove("toId");
    }
    graph
}

#[test]
fn original_large_weight_captures_preserve_rescaling_and_refusals() {
    let cases: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/compact_legacy_weights.json"
        ))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(cases.len(), 4); // Three rewrite cases and the original empty penalty case.
    for name in [
        "absolute_rescale",
        "balanced_noop",
        "tanh_refusal",
        "empty_penalty",
    ] {
        let found: Vec<_> = cases.iter().filter(|c| c["name"] == name).collect();
        assert_eq!(found.len(), 1, "missing or duplicate {name}");
        let case = found[0];
        assert_eq!(case["revision"], "60d6b4e5d3af20afbaaeb3420d588ad673ab8dab");
        assert_eq!(case["test"], "test/compact/SimplifyLargeWeights.ts");
        if name == "empty_penalty" {
            assert_eq!(
                case["input"],
                json!({"neurons":[],"synapses":[],"input":0,"output":0})
            );
            assert_eq!(case["preparation"], "raw export; penalty only");
            assert_eq!(case["operation"], "calculateWeightBiasPenalty");
            assert_eq!(case["penalty"].as_f64().unwrap(), 0.0);
            assert!(case.get("changed").is_none());
            continue;
        }
        assert_eq!(case["preparation"], "normaliseCreatureExport(input)");
        assert_eq!(case["operation"], "simplifyLargeWeights");
        assert!(case["mcmcTemperature"].is_null()); // Omitted by the original calls.
        let balanced = name == "balanced_noop";
        let squash = match name {
            "absolute_rescale" => "ABSOLUTE",
            "balanced_noop" => "IDENTITY",
            _ => "TANH",
        };
        assert_eq!(
            case["input"],
            json!({
                "neurons": [
                    {"uuid":"hidden-0", "type":"hidden", "squash":squash,
                     "bias":if balanced {json!(0.25)} else {json!(1000000)}},
                    {"uuid":"output-0", "type":"output", "squash":"IDENTITY", "bias":0}
                ],
                "synapses": [
                    {"fromUUID":"input-0", "toUUID":"hidden-0",
                     "weight":if balanced {json!(1.5)} else {json!(1000000)}},
                    {"fromUUID":"hidden-0", "toUUID":"output-0",
                     "weight":if balanced {-0.75} else {1e-6}}
                ], "input":1, "output":1
            })
        );
        let before = &case["before"];
        let after = &case["after"];
        assert_eq!(wire(before), case["input"]);
        let mut expected = before.clone();
        if name == "absolute_rescale" {
            assert_eq!(case["changed"], true);
            // c = sqrt(1e6 / 1e-6) = 1e6; bias/inbound divide, outbound multiplies.
            expected["neurons"][0]["bias"] = json!(1);
            expected["synapses"][0]["weight"] = json!(1);
            expected["synapses"][1]["weight"] = json!(1);
            assert_eq!(case["beforeMax"].as_f64().unwrap(), 1e6);
            assert_eq!(case["afterMax"].as_f64().unwrap(), 1.0);
            // Two of four magnitudes cost 0.999 * 6/12; the other two cost zero.
            assert_eq!(
                case["beforePenalty"].as_f64().unwrap(),
                2.0 * (0.999 * 6.0 / 12.0) / 4.0
            );
            assert_eq!(case["afterPenalty"].as_f64().unwrap(), 0.0);
        } else {
            assert_eq!(case["changed"], false);
            assert_eq!(case["beforeJson"], case["afterJson"]);
            let expected_max = if name == "balanced_noop" { 1.5 } else { 1e6 };
            assert_eq!(case["beforeMax"].as_f64().unwrap(), expected_max);
            assert_eq!(case["afterMax"], case["beforeMax"]);
            assert_eq!(case["afterPenalty"], case["beforePenalty"]);
            let expected_penalty = if name == "balanced_noop" {
                0.999 * 1.5_f64.log10() / 12.0 / 4.0
            } else {
                0.24975
            };
            // Formula recomputation allowance, not a rescaling/activation threshold.
            assert!(
                (case["beforePenalty"].as_f64().unwrap() - expected_penalty).abs()
                    <= 8.0 * f64::EPSILON
            );
        }
        assert_eq!(after, &expected);
        for (text, graph) in [("beforeJson", before), ("afterJson", after)] {
            assert_eq!(
                serde_json::from_str::<Value>(case[text].as_str().unwrap()).unwrap(),
                *graph
            );
        }
        // Canonical handles are preserved, and every wire endpoint remains consistent.
        for graph in [before, after] {
            let neurons = graph["neurons"].as_array().unwrap();
            assert_ne!(neurons[0]["id"], neurons[1]["id"]);
            for edge in graph["synapses"].as_array().unwrap() {
                for (uuid, id) in [("fromUUID", "fromId"), ("toUUID", "toId")] {
                    let expected_id = if edge[uuid] == "input-0" {
                        json!(0)
                    } else {
                        neurons.iter().find(|n| n["uuid"] == edge[uuid]).unwrap()["id"].clone()
                    };
                    assert_eq!(edge[id], expected_id);
                }
            }
        }
    }
}
