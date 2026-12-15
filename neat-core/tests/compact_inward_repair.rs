//! Producer-repair parity: these expectations are frozen from NEAT-AI's
//! coalesceInwardDuplicates and clearStaleSynapseRoles before their retirement.
use neat_core::compact_creature_json;
use serde_json::{Value, json};

fn repair(creature: Value, clear: bool) -> Value {
    serde_json::from_str(&compact_creature_json(
        &json!({
            "mode":"repairInward", "neuronUUID":"target", "clearRoles":clear,
            "creature":creature
        })
        .to_string(),
    ))
    .unwrap()
}

fn creature(squash: &str, synapses: Value) -> Value {
    json!({"input":1,"output":1,"neurons":[
        {"type":"hidden","uuid":"target","squash":squash,"bias":0}],
        "synapses":synapses,"memetic":{"biases":{},"weights":{}}})
}

#[test]
fn repair_is_target_only_and_preserves_first_row_metadata_and_encounter_order() {
    let original = creature(
        "MAXIMUM",
        json!([
            {"fromUUID":"missing","toUUID":"elsewhere","weight":2,"tags":[{"name":"x","value":"first"}]},
            {"fromUUID":"input-0","toUUID":"target","weight":0.25,"tags":[{"name":"a","value":"1"}],"custom":"first"},
            {"fromUUID":"missing","toUUID":"elsewhere","weight":3,"tags":[{"name":"x","value":"second"}],"frozen":true},
            {"fromUUID":"input-0","toUUID":"target","weight":0.5,"type":"positive","tags":[{"name":"a","value":"1"},{"name":"a","value":"2"}]},
            {"fromUUID":"input-0","toUUID":"target","weight":0.25,"type":"negative","tags":[]}
        ]),
    );
    let result = repair(original.clone(), false);
    assert_eq!(result["ok"], true, "{result}");
    assert_eq!(result["merged"], 2);
    assert_eq!(result["cleared"], 0);
    assert_eq!(result["sourceRows"], json!([[0], [1, 3, 4], [2]]));
    let rows = &result["creature"]["synapses"];
    assert_eq!(rows[0], original["synapses"][0]);
    assert_eq!(rows[2], original["synapses"][2]);
    assert_eq!(rows[1]["weight"], 1.0); // 0.25 + 0.5 + 0.25, even for MAXIMUM.
    assert_eq!(rows[1]["type"], "positive");
    assert_eq!(rows[1]["custom"], "first");
    assert!(rows[1].get("frozen").is_none());
    assert_eq!(
        rows[1]["tags"],
        json!([{"name":"a","value":"1"},{"name":"a","value":"2"}])
    );
    assert_eq!(result["creature"]["memetic"], original["memetic"]);
    assert_eq!(result["creature"]["neurons"], original["neurons"]);
}

#[test]
fn incomplete_if_roles_remain_distinct_until_explicitly_cleared() {
    let original = creature(
        "IF",
        json!([
            {"fromUUID":"input-0","toUUID":"target","weight":0.25,"tags":[{"name":"keep","value":"yes"}]},
            {"fromUUID":"input-0","toUUID":"target","weight":0.5,"type":"positive"},
            {"fromUUID":"input-0","toUUID":"target","weight":0.25,"type":"condition"}
        ]),
    );
    let unchanged = repair(original.clone(), false);
    assert_eq!(unchanged["ok"], true, "{unchanged}");
    assert_eq!(unchanged["outcome"], "noOp");
    assert_eq!(unchanged["creature"]["synapses"], original["synapses"]);
    let cleared = repair(original.clone(), true);
    assert_eq!(cleared["ok"], true, "{cleared}");
    assert_eq!(cleared["cleared"], 2);
    assert_eq!(cleared["clearedRows"], json!([1, 2]));
    assert_eq!(cleared["merged"], 2);
    assert_eq!(cleared["creature"]["synapses"][0]["weight"], 1.0);
    assert!(cleared["creature"]["synapses"][0].get("type").is_none());
    assert_eq!(
        cleared["creature"]["synapses"][0]["tags"],
        original["synapses"][0]["tags"]
    );
    assert!(cleared["creature"]["synapses"][0].get("frozen").is_none());
    let again = repair(cleared["creature"].clone(), true);
    assert_eq!(again["cleared"], 0);
    assert_eq!(again["merged"], 0);
    assert_eq!(again["outcome"], "noOp");
}

#[test]
fn clearing_a_single_row_keeps_metadata_and_reports_change_without_merge() {
    let original = creature(
        "IDENTITY",
        json!([
            {"fromUUID":"missing","toUUID":"target","weight":2,"type":"negative","tags":[]}
        ]),
    );
    let result = repair(original, true);
    assert_eq!(result["ok"], true, "{result}");
    assert_eq!(result["merged"], 0);
    assert_eq!(result["cleared"], 1);
    assert_eq!(result["outcome"], "changed");
    assert_eq!(result["creature"]["synapses"][0]["tags"], json!([]));
    assert!(result["creature"]["synapses"][0].get("frozen").is_none());
}

#[test]
fn repair_refuses_to_merge_or_clear_a_frozen_synapse() {
    // Issue #964: the same repairs on frozen rows are refused, not applied.
    let merge = creature(
        "IDENTITY",
        json!([
            {"fromUUID":"input-0","toUUID":"target","weight":0.25},
            {"fromUUID":"input-0","toUUID":"target","weight":0.5,"frozen":true}
        ]),
    );
    let clear = creature(
        "IDENTITY",
        json!([{"fromUUID":"missing","toUUID":"target","weight":2,"type":"negative","frozen":true}]),
    );
    for (original, clear_roles) in [(merge, false), (clear, true)] {
        let result = repair(original, clear_roles);
        assert_eq!(result["ok"], false, "{result}");
        assert_eq!(result["failure"]["reason"], "FROZEN_TOPOLOGY", "{result}");
    }
}

#[test]
fn repair_refuses_absent_target_and_options_in_other_modes() {
    let graph = creature("IF", json!([]));
    for request in [
        json!({"mode":"repairInward","creature":graph}),
        json!({"mode":"repairInward","neuronUUID":"absent","creature":graph}),
        json!({"mode":"mergeDuplicates","clearRoles":true,"creature":graph}),
        json!({"mode":"safe","clearRoles":true,"creature":graph}),
    ] {
        let response: Value =
            serde_json::from_str(&compact_creature_json(&request.to_string())).unwrap();
        assert_eq!(response["ok"], false);
        assert!(response.get("creature").is_none());
    }
}

#[test]
fn empty_incoming_tags_keep_first_tag_shape_and_repair_can_be_a_noop() {
    for tags in [
        None,
        Some(json!([])),
        Some(json!([
            {"name":"x","value":"a"},{"name":"x","value":"a"}
        ])),
    ] {
        let mut first = json!({"fromUUID":"input-0","toUUID":"target","weight":0.25});
        if let Some(tags) = &tags {
            first["tags"] = tags.clone();
        }
        let graph = creature(
            "IDENTITY",
            json!([
                first,{"fromUUID":"input-0","toUUID":"target","weight":0.75,"tags":[]}
            ]),
        );
        let answer = repair(graph, false);
        assert_eq!(answer["ok"], true, "{answer}");
        assert_eq!(answer["creature"]["synapses"][0].get("tags"), tags.as_ref());
        let again = repair(answer["creature"].clone(), false);
        assert_eq!(again["outcome"], "noOp");
        assert_eq!(again["sourceRows"], json!([[0]]));
    }
}
