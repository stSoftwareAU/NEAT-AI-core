//! Frozen target-edit semantics from Ockham merge/substitute and Rebase ablation.
use neat_core::{
    CreatureExport, ablate_mean_target, merge_affine_target, substitute_constant_target,
};
use serde_json::json;

fn graph() -> CreatureExport {
    serde_json::from_value(
        json!({"input":1,"output":2,"forwardOnly":true,"semanticVersion":"4.0.0",
        "memetic":{"biases":{},"weights":{}},"neurons":[
        {"uuid":"constant","id":7,"type":"constant","bias":0.5},
        {"uuid":"a","id":8,"type":"hidden","bias":0,"squash":"TANH"},
        {"uuid":"b","id":9,"type":"hidden","bias":0.25,"squash":"SINUSOID"},
        {"uuid":"dead","id":10,"type":"hidden","bias":0,"squash":"unrelated-incomplete"},
        {"uuid":"output-0","id":-1,"type":"output","bias":9007199254740992.0,"squash":"IDENTITY"},
        {"uuid":"output-1","id":-2,"type":"output","bias":-0.0,"squash":"IDENTITY"}],
        "synapses":[
        {"fromUUID":"input-0","toUUID":"a","weight":1},
        {"fromUUID":"input-0","toUUID":"b","weight":2},
        {"fromUUID":"a","toUUID":"output-0","weight":9007199254740992.0},
        {"fromUUID":"b","toUUID":"output-0","weight":1},
        {"fromUUID":"b","toUUID":"output-1","weight":-0.0},
        {"fromUUID":"b","toUUID":"output-0","weight":-9007199254740992.0},
        {"fromUUID":"input-0","toUUID":"output-1","weight":2},
        {"fromUUID":"constant","toUUID":"output-1","weight":0.5}]}),
    )
    .unwrap()
}

#[test]
fn affine_merge_keeps_sequential_arithmetic_first_edge_and_report_order() {
    let before = graph();
    let saved = serde_json::to_string(&before).unwrap();
    let result = merge_affine_target(&before, "a", "b", 1.0, 1.0).unwrap();
    assert_eq!(serde_json::to_string(&before).unwrap(), saved);
    assert_eq!(
        result
            .bias_updates
            .iter()
            .map(|b| (b.0.as_str(), b.1.to_bits(), b.2.to_bits()))
            .collect::<Vec<_>>(),
        vec![
            (
                "output-0",
                9007199254740992.0f64.to_bits(),
                9007199254740992.0f64.to_bits()
            ),
            ("output-1", (-0.0f64).to_bits(), (-0.0f64).to_bits()),
            (
                "output-0",
                9007199254740992.0f64.to_bits(),
                0.0f64.to_bits()
            )
        ]
    );
    assert_eq!(
        result
            .absorbed
            .iter()
            .map(|a| (
                a.to_uuid.as_str(),
                a.added_weight.to_bits(),
                a.weight_after.to_bits(),
                a.merged
            ))
            .collect::<Vec<_>>(),
        vec![
            (
                "output-0",
                1.0f64.to_bits(),
                9007199254740992.0f64.to_bits(),
                true
            ),
            ("output-1", (-0.0f64).to_bits(), (-0.0f64).to_bits(), false),
            (
                "output-0",
                (-9007199254740992.0f64).to_bits(),
                0.0f64.to_bits(),
                true
            )
        ]
    );
    let edges = &result.creature.synapses;
    assert_eq!(
        edges
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("input-0", "a"),
            ("a", "output-0"),
            ("input-0", "output-1"),
            ("constant", "output-1"),
            ("a", "output-1")
        ]
    );
    assert!(result.creature.neurons.iter().any(|n| n.uuid == "dead"));
    assert!(result.creature.memetic.is_none());
    assert_eq!(result.creature.semantic_version, before.semantic_version);
    assert_eq!(result.creature.forward_only, before.forward_only);
    assert_eq!(result.creature.neurons[1].id, Some(8));
}

#[test]
fn affine_zero_offset_skips_bias_arithmetic_and_reports_including_negative_zero() {
    for offset in [0.0, -0.0] {
        let before = graph();
        let result = merge_affine_target(&before, "a", "b", 0.5, offset).unwrap();
        assert!(result.bias_updates.is_empty());
        for target in ["output-0", "output-1"] {
            assert_eq!(
                result
                    .creature
                    .neurons
                    .iter()
                    .find(|n| n.uuid == target)
                    .unwrap()
                    .bias
                    .to_bits(),
                before
                    .neurons
                    .iter()
                    .find(|n| n.uuid == target)
                    .unwrap()
                    .bias
                    .to_bits()
            );
        }
    }
}

#[test]
fn affine_rejects_any_typed_parallel_even_beside_an_ordinary_row() {
    let mut before = graph();
    let mut typed = before.synapses[2].clone();
    typed.synapse_type = Some("positive".into());
    before.synapses.push(typed);
    let saved = before.clone();
    assert!(merge_affine_target(&before, "a", "b", 1.0, 0.0).is_err());
    assert_eq!(before, saved);
}

#[test]
fn substitution_preserves_id_roles_and_zero_bits_and_moves_after_leading_constants() {
    let mut before = graph();
    before.neurons[2].squash = Some("unknown-but-being-replaced".into());
    before.synapses[3].synapse_type = Some("condition".into());
    let saved = serde_json::to_string(&before).unwrap();
    let result = substitute_constant_target(&before, "b", -0.0).unwrap();
    assert_eq!(serde_json::to_string(&before).unwrap(), saved);
    assert_eq!(
        result
            .neurons
            .iter()
            .map(|n| n.uuid.as_str())
            .collect::<Vec<_>>(),
        vec!["constant", "b", "a", "dead", "output-0", "output-1"]
    );
    assert_eq!(result.neurons[1].id, Some(9));
    assert_eq!(result.neurons[1].neuron_type, "constant");
    assert_eq!(result.neurons[1].squash, None);
    assert_eq!(result.neurons[1].bias.to_bits(), (-0.0f64).to_bits());
    assert_eq!(
        result.synapses,
        before
            .synapses
            .iter()
            .filter(|s| s.to_uuid != "b")
            .cloned()
            .collect::<Vec<_>>()
    );
    assert!(result.memetic.is_none());
    assert_eq!(result.semantic_version, before.semantic_version);
    assert_eq!(result.forward_only, before.forward_only);
}

#[test]
fn ablation_uses_each_original_outgoing_term_without_cleanup() {
    let before = graph();
    let saved = serde_json::to_string(&before).unwrap();
    let result = ablate_mean_target(&before, "b", 1.0).unwrap();
    assert_eq!(serde_json::to_string(&before).unwrap(), saved);
    assert_eq!(
        result
            .neurons
            .iter()
            .find(|n| n.uuid == "output-0")
            .unwrap()
            .bias
            .to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(
        result
            .neurons
            .iter()
            .find(|n| n.uuid == "output-1")
            .unwrap()
            .bias
            .to_bits(),
        (-0.0f64).to_bits()
    );
    assert!(result.neurons.iter().any(|n| n.uuid == "dead"));
    assert_eq!(
        result.synapses,
        before
            .synapses
            .iter()
            .filter(|s| s.to_uuid != "b" && s.from_uuid != "b")
            .cloned()
            .collect::<Vec<_>>()
    );
    assert!(result.memetic.is_none());
    assert_eq!(result.semantic_version, before.semantic_version);
}

#[test]
fn ablation_permits_no_outgoing_and_ordinary_self_loops_as_the_replay_did() {
    let mut before = graph();
    before.synapses.retain(|s| s.from_uuid != "b");
    assert!(ablate_mean_target(&before, "b", 1.0).is_ok());
    before.synapses.push(neat_core::SynapseExport {
        from_uuid: "b".into(),
        to_uuid: "b".into(),
        weight: 2.0,
        synapse_type: None,
        frozen: None,
    });
    let result = ablate_mean_target(&before, "b", 1.0).unwrap();
    assert!(result.neurons.iter().all(|n| n.uuid != "b"));
}

#[test]
fn target_operations_retain_original_refusals_without_mutating_the_graph() {
    let before = graph();
    let saved = before.clone();
    assert!(merge_affine_target(&before, "a", "a", 1.0, 0.0).is_err());
    assert!(merge_affine_target(&before, "a", "b", f64::NAN, 0.0).is_err());
    assert!(substitute_constant_target(&before, "output-0", 0.5).is_err());
    assert!(substitute_constant_target(&before, "dead", 0.5).is_err());
    assert!(substitute_constant_target(&before, "b", f64::INFINITY).is_err());
    assert!(ablate_mean_target(&before, "b", f64::INFINITY).is_err());
    assert_eq!(before, saved);
    let mut typed = before.clone();
    typed.synapses[1].synapse_type = Some("positive".into());
    assert!(ablate_mean_target(&typed, "b", 1.0).is_err());
    let mut aggregate = before;
    aggregate.neurons[4].squash = Some("MAXIMUM".into());
    assert!(ablate_mean_target(&aggregate, "b", 1.0).is_err());
    assert!(merge_affine_target(&aggregate, "a", "b", 1.0, 0.0).is_err());
}

#[test]
fn affine_merge_and_substitution_do_not_reject_roles_on_the_removed_sources_inward_rows() {
    let mut before = graph();
    before.neurons[2].squash = Some("IF".into());
    before.synapses[1].synapse_type = Some("condition".into());
    // The existing merge only guards outgoing roles and destination semantics;
    // substitution deliberately accepts an aggregate source. Neither compiles
    // unrelated/intermediate topology before removing or replacing that source.
    assert!(merge_affine_target(&before, "a", "b", 1.0, 0.0).is_ok());
    assert!(substitute_constant_target(&before, "b", 0.5).is_ok());
    assert!(ablate_mean_target(&before, "b", 0.5).is_err());
}

#[test]
fn affine_changes_only_first_ordinary_parallel() {
    let mut before = graph();
    let mut second = before.synapses[2].clone();
    second.weight = -0.0;
    before.synapses.push(second);
    let result = merge_affine_target(&before, "a", "b", 1.0, 0.0).unwrap();
    let weights: Vec<_> = result
        .creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == "a" && s.to_uuid == "output-0")
        .map(|s| s.weight.to_bits())
        .collect();
    assert_eq!(weights, vec![0.0f64.to_bits(), (-0.0f64).to_bits()]);
}

#[test]
fn target_edits_preserve_partial_graph_width_declarations() {
    for (input, output) in [(0, 0), (usize::MAX, usize::MAX)] {
        let mut before = graph();
        before.input = input;
        before.output = output;
        for result in [
            merge_affine_target(&before, "a", "b", 1.0, 0.0).map(|r| r.creature),
            substitute_constant_target(&before, "b", 0.5),
            ablate_mean_target(&before, "b", 0.5),
        ] {
            let result = result.unwrap();
            assert_eq!((result.input, result.output), (input, output));
        }
    }
}
