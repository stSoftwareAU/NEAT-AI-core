//! Frozen mergeDuplicateSynapses and tag-dedup cases from NEAT-AI.
use neat_core::compact_creature_json;
use serde_json::{Value, json};

fn merge(creature: Value) -> Value {
    serde_json::from_str(&compact_creature_json(
        &json!({
            "mode":"mergeDuplicates","creature":creature
        })
        .to_string(),
    ))
    .unwrap()
}

#[test]
fn duplicate_prepass_sums_weights_keeps_first_role_and_does_no_other_cleanup() {
    let answer = merge(json!({"input":1,"output":1,"neurons":[
        {"type":"hidden","uuid":"hidden-0","squash":"IDENTITY","bias":0},
        {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0.1}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"output-0","weight":0.5},
            {"fromUUID":"input-0","toUUID":"output-0","weight":-0.2},
            {"fromUUID":"input-0","toUUID":"hidden-0","weight":0.1,"type":"condition"},
            {"fromUUID":"input-0","toUUID":"hidden-0","weight":0.2,"type":"condition"},
            {"fromUUID":"input-0","toUUID":"hidden-0","weight":0.3,"type":"positive"}],
        "memetic":{"generation":0,"score":0,"biases":{},"weights":{}}
    }));
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["merged"], 3);
    let creature = &answer["creature"];
    assert_eq!(creature["neurons"].as_array().unwrap().len(), 2);
    assert!(creature.get("memetic").is_none());
    let edges = creature["synapses"].as_array().unwrap();
    assert_eq!(edges.len(), 2);
    assert_eq!(edges[0]["toUUID"], "output-0");
    assert_eq!(edges[0]["weight"], 0.3);
    assert!((edges[1]["weight"].as_f64().unwrap() - 0.6).abs() < 1e-15);
    assert_eq!(edges[1]["type"], "condition");
}

#[test]
fn incomplete_if_retains_distinct_roles_and_noop_memetic() {
    let creature = json!({"input":1,"output":1,"neurons":[
        {"type":"output","uuid":"output-0","squash":"IF","bias":0}],
        "synapses":[
            {"fromUUID":"input-0","toUUID":"output-0","weight":0.3,"type":"condition"},
            {"fromUUID":"input-0","toUUID":"output-0","weight":0.5,"type":"positive"}],
        "memetic":{"biases":{},"weights":{}}
    });
    let answer = merge(creature.clone());
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["merged"], 0);
    assert_eq!(answer["outcome"], "noOp");
    assert_eq!(answer["creature"]["synapses"], creature["synapses"]);
    assert_eq!(answer["creature"]["memetic"], creature["memetic"]);
}

#[test]
fn duplicate_tags_union_by_value_in_original_row_order_across_roles() {
    let answer = merge(json!({"input":1,"output":1,"neurons":[
    {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0}],
    "synapses":[
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.25,"tags":[{"name":"meta","value":"a"}]},
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.5,"type":"positive","tags":[{"name":"meta","value":"b"}]},
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.25,"tags":[{"name":"meta","value":"a"},{"name":"meta","value":"c"}]}
    ]}));
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["creature"]["synapses"][0]["weight"], 1.0);
    assert_eq!(answer["creature"]["synapses"][0]["type"], "positive");
    assert_eq!(
        answer["creature"]["synapses"][0]["tags"],
        json!([
            {"name":"meta","value":"a"},{"name":"meta","value":"b"},{"name":"meta","value":"c"}
        ])
    );
}

#[test]
fn ingestion_prepass_accepts_dangling_edges_and_uses_legacy_addition_for_aggregates() {
    let answer = merge(json!({"input":1,"output":1,"neurons":[
    {"type":"output","uuid":"output-0","squash":"MAXIMUM","bias":0}],
    "synapses":[
        {"fromUUID":"missing","toUUID":"output-0","weight":0.25},
        {"fromUUID":"missing","toUUID":"output-0","weight":0.75},
        {"fromUUID":"missing","toUUID":"also-missing","weight":0.25},
        {"fromUUID":"missing","toUUID":"also-missing","weight":0.75}
    ]}));
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["merged"], 2);
    assert_eq!(answer["creature"]["synapses"][0]["weight"], 1.0);
    assert_eq!(answer["creature"]["synapses"][1]["weight"], 1.0);
}

#[test]
fn native_lineage_tracks_interleaved_duplicates_and_untyped_if_is_distinct() {
    use neat_core::compact_duplicate_synapses::merge_duplicate_synapses;
    let creature = serde_json::from_value(json!({"input":1,"output":1,"neurons":[
    {"type":"output","uuid":"output-0","squash":"IF","bias":0}],
    "synapses":[
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.25},
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.5,"type":"positive"},
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.75}
    ]}))
    .unwrap();
    let result = merge_duplicate_synapses(&creature).unwrap();
    assert_eq!(result.merged, 1);
    assert_eq!(result.source_rows, vec![vec![0, 2], vec![1]]);
    assert_eq!(result.creature.synapses[0].weight, 1.0);
    assert_eq!(result.creature.synapses[0].synapse_type, None);
    assert_eq!(
        result.creature.synapses[1].synapse_type.as_deref(),
        Some("positive")
    );
    assert_eq!(
        merge_duplicate_synapses(&result.creature).unwrap().merged,
        0
    );
}

#[test]
fn merging_a_frozen_row_into_an_unfrozen_one_is_refused() {
    // Issue #964: the merged row would carry weight 1.0 where the frozen row
    // held 0.75, and would drop the frozen mark, so the merge is refused
    // instead of silently unfreezing the synapse.
    let answer = merge(json!({"input":1,"output":1,"neurons":[
    {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0}],
    "synapses":[
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.25},
        {"fromUUID":"input-0","toUUID":"output-0","weight":0.75,"frozen":true}
    ]}));
    assert_eq!(answer["ok"], false, "{answer}");
    assert_eq!(answer["failure"]["reason"], "FROZEN_TOPOLOGY", "{answer}");
}

#[test]
fn empty_later_tags_preserve_first_rows_exact_tag_shape() {
    for first in [
        json!({}),
        json!({"tags": []}),
        json!({"tags": [{"name":"a","value":"b"},{"name":"a","value":"b"}]}),
    ] {
        let mut edge = json!({"fromUUID":"input-0","toUUID":"output-0","weight":0.25});
        edge.as_object_mut()
            .unwrap()
            .extend(first.as_object().unwrap().clone());
        let answer = merge(json!({"input":1,"output":1,"neurons":[
            {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0}],
            "synapses":[edge,{"fromUUID":"input-0","toUUID":"output-0","weight":0.75,"tags":[]}]}));
        assert_eq!(answer["ok"], true, "{answer}");
        assert_eq!(
            answer["creature"]["synapses"][0].get("tags"),
            first.get("tags")
        );
    }
}
