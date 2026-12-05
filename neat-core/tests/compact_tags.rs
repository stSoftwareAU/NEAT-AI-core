//! Tag preservation follows canonical structural rewrites.
use neat_core::compact_complement_bypass::bypass_complement_with_tags;
use neat_core::compact_identity_chain::fold_identity_chain_with_tags;
use neat_core::compact_parallel_bridge::merge_parallel_bridges_with_tags;
use neat_core::compact_tags::{CompactTag, CompactionTags};
use neat_core::creature::CreatureExport;
use serde_json::json;

fn tag(name: &str, value: &str) -> CompactTag {
    CompactTag {
        name: name.into(),
        value: value.into(),
    }
}
fn chain(squash: &str) -> CreatureExport {
    serde_json::from_value(json!({"input":1,"output":1,"neurons":[
        {"uuid":"h","type":"hidden","squash":squash,"bias":0.0},
        {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
        "synapses":[{"fromUUID":"input-0","toUUID":"h","weight":1.0},
        {"fromUUID":"h","toUUID":"output-0","weight":0.8}]}))
    .unwrap()
}
fn tagged_chain(c: &CreatureExport) -> CompactionTags {
    let mut tags = CompactionTags::default();
    tags.synapses.insert(
        CompactionTags::synapse_key(&c.synapses[0]),
        vec![tag("source", "training"), tag("shared", "yes")],
    );
    tags.synapses.insert(
        CompactionTags::synapse_key(&c.synapses[1]),
        vec![tag("layer", "output"), tag("shared", "yes")],
    );
    tags.neurons
        .insert("output-0".into(), vec![tag("role", "output")]);
    tags
}
#[test]
fn complement_bypass_merges_both_edges_tags_without_duplicates() {
    let c = chain("COMPLEMENT");
    let mut tags = tagged_chain(&c);
    let result = bypass_complement_with_tags(&c, false, &mut tags);
    assert!(result.changed());
    assert_eq!(
        tags.synapses[&CompactionTags::synapse_key(&result.creature.synapses[0])],
        vec![
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
    assert_eq!(tags.synapses.len(), 1);
    assert_eq!(tags.neurons["output-0"], vec![tag("role", "output")]);
}
#[test]
fn complement_bypass_keeps_existing_tags_before_merged_path_tags() {
    let mut c = chain("COMPLEMENT");
    c.synapses.push(
        serde_json::from_value(json!({"fromUUID":"input-0","toUUID":"output-0","weight":0.3}))
            .unwrap(),
    );
    let mut tags = tagged_chain(&c);
    tags.synapses.insert(
        CompactionTags::synapse_key(&c.synapses[2]),
        vec![tag("path", "direct")],
    );
    let result = bypass_complement_with_tags(&c, false, &mut tags);
    assert_eq!(
        tags.synapses[&CompactionTags::synapse_key(&result.creature.synapses[0])],
        vec![
            tag("path", "direct"),
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
}
#[test]
fn identity_relay_merges_tags_on_the_rewired_edge() {
    let c = chain("IDENTITY");
    let mut tags = tagged_chain(&c);
    let result = fold_identity_chain_with_tags(&c, &mut tags);
    assert!(result.changed());
    assert_eq!(
        tags.synapses[&CompactionTags::synapse_key(&result.creature.synapses[0])],
        vec![
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
}
#[test]
fn parallel_bridges_merge_neuron_tags_and_move_inbound_tags() {
    let c:CreatureExport=serde_json::from_value(json!({"input":2,"output":1,"neurons":[
      {"uuid":"a","type":"hidden","squash":"IDENTITY","bias":0.0},
      {"uuid":"b","type":"hidden","squash":"IDENTITY","bias":0.0},
      {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
      "synapses":[{"fromUUID":"input-0","toUUID":"a","weight":0.5},{"fromUUID":"a","toUUID":"output-0","weight":1.0},
      {"fromUUID":"input-1","toUUID":"b","weight":0.3},{"fromUUID":"b","toUUID":"output-0","weight":1.0}]})).unwrap();
    let mut tags = CompactionTags::default();
    tags.neurons
        .insert("a".into(), vec![tag("role", "primary")]);
    tags.neurons
        .insert("b".into(), vec![tag("role", "secondary")]);
    tags.synapses.insert(
        CompactionTags::synapse_key(&c.synapses[0]),
        vec![tag("channel", "A")],
    );
    let result = merge_parallel_bridges_with_tags(&c, &mut tags).unwrap();
    assert_eq!(result.removed_neurons, 1);
    assert_eq!(
        tags.neurons["b"],
        vec![tag("role", "secondary"), tag("role", "primary")]
    );
    assert!(!tags.neurons.contains_key("a"));
    assert_eq!(
        tags.synapses[&("input-0".into(), "b".into(), None)],
        vec![tag("channel", "A")]
    );
}
#[test]
fn refused_parallel_merge_leaves_tags_untouched() {
    let c = chain("TANH");
    let mut tags = tagged_chain(&c);
    let before = tags.clone();
    let result = merge_parallel_bridges_with_tags(&c, &mut tags).unwrap();
    assert_eq!(result.removed_neurons, 0);
    assert_eq!(tags, before);
}

#[test]
fn constant_merge_retains_the_tags_of_every_replaced_edge() {
    let c: CreatureExport = serde_json::from_value(json!({"input":1,"output":1,"neurons":[
      {"uuid":"c1","type":"constant","bias":1.0},
      {"uuid":"c2","type":"constant","bias":1.0},
      {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
      "synapses":[{"fromUUID":"c1","toUUID":"output-0","weight":0.5},
      {"fromUUID":"c2","toUUID":"output-0","weight":0.25},
      {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
    .unwrap();
    let mut tags = tagged_chain(&c);
    let result =
        neat_core::compact_constant_merge::merge_redundant_constants_with_tags(&c, &mut tags);
    assert!(result.changed());
    assert_eq!(
        tags.synapses[&("constant-0".into(), "output-0".into(), None)],
        vec![
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
    assert_eq!(tags.synapses.len(), 1);
}

#[test]
fn identity_chain_from_a_listed_source_merges_both_edges_tags() {
    let mut c = chain("IDENTITY");
    c.neurons.insert(
        0,
        serde_json::from_value(
            json!({"uuid":"source","type":"hidden","squash":"IDENTITY","bias":0.0}),
        )
        .unwrap(),
    );
    c.synapses[0].from_uuid = "source".into();
    c.synapses.push(
        serde_json::from_value(json!({"fromUUID":"input-0","toUUID":"source","weight":0.5}))
            .unwrap(),
    );
    let mut tags = tagged_chain(&c);
    let result = fold_identity_chain_with_tags(&c, &mut tags);
    assert_eq!(result.removed_neuron.as_deref(), Some("h"));
    assert_eq!(
        tags.synapses[&("source".into(), "output-0".into(), None)],
        vec![
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
}

#[test]
fn recursive_cleanup_splices_carry_tags_all_the_way_to_the_output() {
    let mut c = chain("IDENTITY");
    c.forward_only = true;
    let mut tags = tagged_chain(&c);
    let result = neat_core::prune_cleanup::cleanup_creature_with_tags(
        &c,
        neat_core::CleanupOptions {
            splice_identity: true,
            ..Default::default()
        },
        &mut tags,
    )
    .unwrap();
    assert!(result.changed);
    assert_eq!(
        tags.synapses[&("input-0".into(), "output-0".into(), None)],
        vec![
            tag("source", "training"),
            tag("shared", "yes"),
            tag("layer", "output")
        ]
    );
}

#[test]
fn constant_if_collapse_keeps_selected_branch_tags_after_removing_roles() {
    let c: CreatureExport = serde_json::from_value(json!({"input":2,"output":1,"neurons":[
      {"uuid":"c","type":"constant","bias":1.0},
      {"uuid":"output-0","type":"output","squash":"IF","bias":0.0}],
      "synapses":[{"fromUUID":"c","toUUID":"output-0","weight":1.0,"type":"condition"},
      {"fromUUID":"input-0","toUUID":"output-0","weight":1.0,"type":"positive"},
      {"fromUUID":"input-1","toUUID":"output-0","weight":1.0,"type":"negative"}]}))
    .unwrap();
    let mut tags = CompactionTags::default();
    tags.synapses.insert(
        CompactionTags::synapse_key(&c.synapses[1]),
        vec![tag("branch", "selected")],
    );
    let result = neat_core::compact_if_collapse::collapse_constant_if_with_tags(&c, &mut tags);
    assert!(result.changed());
    assert_eq!(
        tags.synapses[&("input-0".into(), "output-0".into(), None)],
        vec![tag("branch", "selected")]
    );
}

#[test]
fn constant_merge_preserves_the_legacy_frozen_constant_and_edge_fixture() {
    let request = json!({"creature":{"input":1,"output":1,"forwardOnly":true,"semanticVersion":"4.0.0","neurons":[
      {"uuid":"const-frozen","type":"constant","bias":0.5,"frozen":true},
      {"uuid":"const-locked-edge","type":"constant","bias":0.75},
      {"uuid":"if-neuron","type":"hidden","squash":"IF","bias":0.0},
      {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
      "synapses":[{"fromUUID":"input-0","toUUID":"if-neuron","weight":1.0,"type":"condition"},
      {"fromUUID":"const-frozen","toUUID":"if-neuron","weight":0.6,"type":"positive"},
      {"fromUUID":"const-locked-edge","toUUID":"if-neuron","weight":0.3,"type":"negative","frozen":true},
      {"fromUUID":"if-neuron","toUUID":"output-0","weight":1.0}]}});
    let c: CreatureExport = serde_json::from_value(request["creature"].clone()).unwrap();
    let mut tags = neat_core::compact_tags::parse_request_tags(&request.to_string()).unwrap();
    let result =
        neat_core::compact_constant_merge::merge_redundant_constants_with_tags(&c, &mut tags);
    assert!(!result.changed());
    assert_eq!(result.creature, c);
    let wire = neat_core::compact_tags::creature_value(&result.creature, &tags).unwrap();
    assert_eq!(wire["neurons"][0]["frozen"], true);
    assert_eq!(wire["synapses"][2]["frozen"], true);
}

#[test]
fn constant_folding_respects_each_frozen_boundary() {
    let c: CreatureExport = serde_json::from_value(json!({"input":1,"output":1,"neurons":[
      {"uuid":"c","type":"constant","bias":0.5},
      {"uuid":"output-0","type":"output","squash":"IDENTITY","bias":0.0}],
      "synapses":[{"fromUUID":"c","toUUID":"output-0","weight":0.25},
      {"fromUUID":"input-0","toUUID":"output-0","weight":1.0}]}))
    .unwrap();
    for boundary in ["producer", "consumer", "edge"] {
        let mut tags = CompactionTags::default();
        match boundary {
            "producer" => {
                tags.frozen_neurons.insert("c".into());
            }
            "consumer" => {
                tags.frozen_neurons.insert("output-0".into());
            }
            _ => {
                tags.frozen_synapses
                    .insert(CompactionTags::synapse_key(&c.synapses[0]));
            }
        }
        let result = neat_core::compact_constant_fold::fold_constants_with_tags(&c, &mut tags);
        assert!(!result.changed(), "{boundary}");
        assert_eq!(result.creature, c, "{boundary}");
    }
}

#[test]
fn constant_if_collapse_respects_frozen_neuron_and_inward_edges() {
    let c: CreatureExport = serde_json::from_value(json!({"input":2,"output":1,"neurons":[
      {"uuid":"c","type":"constant","bias":1.0},
      {"uuid":"output-0","type":"output","squash":"IF","bias":0.0}],
      "synapses":[{"fromUUID":"c","toUUID":"output-0","weight":1.0,"type":"condition"},
      {"fromUUID":"input-0","toUUID":"output-0","weight":1.0,"type":"positive"},
      {"fromUUID":"input-1","toUUID":"output-0","weight":1.0,"type":"negative"}]}))
    .unwrap();
    for boundary in 0..4 {
        let mut tags = CompactionTags::default();
        if boundary == 0 {
            tags.frozen_neurons.insert("output-0".into());
        } else {
            tags.frozen_synapses
                .insert(CompactionTags::synapse_key(&c.synapses[boundary - 1]));
        }
        let result = neat_core::compact_if_collapse::collapse_constant_if_with_tags(&c, &mut tags);
        assert!(!result.changed(), "{boundary}");
        assert_eq!(result.creature, c, "{boundary}");
    }
}
