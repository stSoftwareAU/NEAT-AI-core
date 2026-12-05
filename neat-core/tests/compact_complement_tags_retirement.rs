//! Original parallel COMPLEMENT tag regression from CompactTagPreservation.ts.
use neat_core::CreatureExport;
use neat_core::compact_parallel_bridge::merge_parallel_bridges_with_tags;
use neat_core::compact_tags::{CompactTag, CompactionTags};
use serde_json::json;

#[test]
fn parallel_complement_survivor_carries_both_original_neuron_tags() {
    let creature: CreatureExport = serde_json::from_value(json!({
        "input":2,"output":1,"neurons":[
            {"type":"hidden","uuid":"bridge-A","squash":"COMPLEMENT","bias":0},
            {"type":"hidden","uuid":"bridge-B","squash":"COMPLEMENT","bias":0},
            {"type":"output","uuid":"output-0","squash":"IDENTITY","bias":0}
        ],"synapses":[
            {"fromUUID":"input-0","toUUID":"bridge-A","weight":0.5},
            {"fromUUID":"bridge-A","toUUID":"output-0","weight":1.0},
            {"fromUUID":"input-1","toUUID":"bridge-B","weight":0.3},
            {"fromUUID":"bridge-B","toUUID":"output-0","weight":1.0}
        ]
    }))
    .unwrap();
    let alpha = CompactTag {
        name: "variant".into(),
        value: "alpha".into(),
    };
    let beta = CompactTag {
        name: "variant".into(),
        value: "beta".into(),
    };
    let mut tags = CompactionTags::default();
    tags.neurons.insert("bridge-A".into(), vec![alpha.clone()]);
    tags.neurons.insert("bridge-B".into(), vec![beta.clone()]);
    let result = merge_parallel_bridges_with_tags(&creature, &mut tags).unwrap();
    assert_eq!(result.removed_neurons, 1);
    let kept = result
        .creature
        .neurons
        .iter()
        .find(|n| n.neuron_type == "hidden")
        .unwrap();
    let carried = &tags.neurons[&kept.uuid];
    assert!(carried.contains(&alpha));
    assert!(carried.contains(&beta));
}
