//! Characterises the target transform shared by Ockham and Rebase.
use neat_core::{
    CreatureExport, IdentityTargetError, collapse_identity_target, parse_creature_json,
};
use serde_json::json;

fn fixture() -> CreatureExport {
    parse_creature_json(
        &json!({"input":2,"output":2,"neurons":[
            {"type":"hidden","uuid":"relay","bias":0.5,"squash":"IDENTITY"},
            {"type":"output","uuid":"output-0","bias":0.25,"squash":"IDENTITY"},
            {"type":"output","uuid":"output-1","bias":-1.0,"squash":"IDENTITY"}
        ],"synapses":[
            {"fromUUID":"input-0","toUUID":"relay","weight":2.0},
            {"fromUUID":"input-1","toUUID":"relay","weight":-3.0},
            {"fromUUID":"input-0","toUUID":"output-0","weight":5.0},
            {"fromUUID":"relay","toUUID":"output-0","weight":4.0},
            {"fromUUID":"relay","toUUID":"output-1","weight":-2.0}
        ]})
        .to_string(),
    )
    .unwrap()
}

#[test]
fn preserves_parallel_cross_products_and_ordered_bias_reports() {
    let before = fixture();
    let saved = before.clone();
    let result = collapse_identity_target(&before, "relay").unwrap();
    assert_eq!(before, saved);
    assert_eq!(
        result.bias_updates,
        vec![
            ("output-0".into(), 0.25, 2.25),
            ("output-1".into(), -1.0, -2.0)
        ]
    );
    assert_eq!(result.creature.neurons.len(), 2);
    assert_eq!(
        result
            .creature
            .synapses
            .iter()
            .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str(), s.weight))
            .collect::<Vec<_>>(),
        vec![
            ("input-0", "output-0", 13.0),
            ("input-1", "output-0", -12.0),
            ("input-0", "output-1", -4.0),
            ("input-1", "output-1", 6.0)
        ]
    );
    assert_eq!(
        result
            .bypasses
            .iter()
            .map(|b| (b.added_weight, b.weight_after, b.merged))
            .collect::<Vec<_>>(),
        vec![
            (8.0, 13.0, true),
            (-12.0, -12.0, false),
            (-4.0, -4.0, false),
            (6.0, 6.0, false)
        ]
    );
}

#[test]
fn does_not_clean_unrelated_dead_structure_or_sort_surviving_rows() {
    let mut before = fixture();
    let mut dead = before.neurons[0].clone();
    dead.uuid = "dead".into();
    before.neurons.insert(0, dead);
    let result = collapse_identity_target(&before, "relay").unwrap();
    assert_eq!(result.creature.neurons[0].uuid, "dead");
    assert_eq!(result.creature.synapses[1].from_uuid, "input-1");
    assert_eq!(result.creature.synapses[2].from_uuid, "input-0");
}

#[test]
fn rejects_typed_parallel_collision_without_changing_input() {
    let mut before = fixture();
    before.synapses[2].synapse_type = Some("positive".into());
    let saved = before.clone();
    assert!(collapse_identity_target(&before, "relay").is_err());
    assert_eq!(before, saved);
}

#[test]
fn folds_each_outgoing_bias_in_encounter_order_even_when_rounding_differs() {
    let mut before = fixture();
    before.neurons[0].bias = 1.0;
    before.neurons[1].bias = 9007199254740992.0;
    before.synapses[3].weight = 1.0;
    let mut second = before.synapses[3].clone();
    second.weight = -9007199254740992.0;
    before.synapses.push(second);
    let result = collapse_identity_target(&before, "relay").unwrap();
    // (2^53 + 1) rounds back to 2^53 before the last subtraction.
    // Combining the deltas first would instead leave 1.
    assert_eq!(result.creature.neurons[0].bias, 0.0);
    assert_eq!(result.bias_updates.last().unwrap().2, 0.0);
}

#[test]
fn accepts_an_empty_inward_set_without_cascading_other_neurons() {
    let mut before = fixture();
    before.synapses.retain(|s| s.to_uuid != "relay");
    let result = collapse_identity_target(&before, "relay").unwrap();
    assert_eq!(result.creature.neurons[0].bias, 2.25);
    assert_eq!(result.creature.synapses.len(), 1);
    assert!(result.bypasses.is_empty());
}

#[test]
fn refuses_invalid_width_non_identity_and_aggregate_consumers() {
    let mut before = fixture();
    before.input = 0;
    assert!(collapse_identity_target(&before, "relay").is_err());
    let mut before = fixture();
    before.neurons[0].squash = Some("TANH".into());
    assert!(collapse_identity_target(&before, "relay").is_err());
    let mut before = fixture();
    before.neurons[1].squash = Some("MAXIMUM".into());
    assert!(collapse_identity_target(&before, "relay").is_err());
}

fn parallel_fixture(existing: f64) -> CreatureExport {
    parse_creature_json(
        &json!({"input":1,"output":1,"neurons":[
            {"type":"hidden","uuid":"relay","bias":0.0,"squash":"IDENTITY"},
            {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
        ],"synapses":[
            {"fromUUID":"input-0","toUUID":"output-0","weight":existing},
            {"fromUUID":"input-0","toUUID":"relay","weight":0.5},
            {"fromUUID":"relay","toUUID":"output-0","weight":1.0}
        ]})
        .to_string(),
    )
    .unwrap()
}

// Issue #909: the #908 no-new-exact-zero invariant.
#[test]
fn refuses_a_bypass_whose_relay_edge_is_negative_zero() {
    let mut before = fixture();
    before.synapses[1].weight = -0.0;
    let saved = before.clone();
    match collapse_identity_target(&before, "relay") {
        Err(IdentityTargetError::Invalid(message)) => {
            assert!(message.contains("exact-zero edge"), "{message}");
            assert!(message.contains("input-1"), "{message}");
        }
        other => panic!("expected an exact-zero refusal, got {other:?}"),
    }
    assert_eq!(before, saved);
}

#[test]
fn refuses_a_bypass_whose_product_underflows_to_zero() {
    let mut before = fixture();
    before.synapses[0].weight = 1e-200;
    before.synapses[3].weight = 1e-200; // 1e-200 * 1e-200 underflows to +0.0
    match collapse_identity_target(&before, "relay") {
        Err(IdentityTargetError::Invalid(message)) => {
            assert!(message.contains("exact-zero edge"), "{message}");
        }
        other => panic!("expected an exact-zero refusal, got {other:?}"),
    }
}

#[test]
fn refuses_a_bypass_that_cancels_a_parallel_edge_to_exactly_zero() {
    // existing -0.5 + (0.5 * 1.0) == 0.0
    let before = parallel_fixture(-0.5);
    let saved = before.clone();
    match collapse_identity_target(&before, "relay") {
        Err(IdentityTargetError::Invalid(message)) => {
            assert!(message.contains("cancel"), "{message}");
            assert!(message.contains("exact-zero weight"), "{message}");
        }
        other => panic!("expected a cancellation refusal, got {other:?}"),
    }
    assert_eq!(before, saved);
}

#[test]
fn merges_a_parallel_edge_when_the_sum_is_not_zero() {
    // existing -0.25 + (0.5 * 1.0) == 0.25
    let result = collapse_identity_target(&parallel_fixture(-0.25), "relay").unwrap();
    assert_eq!(result.creature.synapses.len(), 1);
    assert_eq!(result.creature.synapses[0].weight, 0.25);
    assert!(result.bypasses[0].merged);
}

#[test]
fn adds_a_new_edge_when_the_product_is_not_zero() {
    let mut before = parallel_fixture(1.0);
    before.synapses.remove(0);
    let result = collapse_identity_target(&before, "relay").unwrap();
    assert_eq!(result.creature.synapses.len(), 1);
    assert_eq!(result.creature.synapses[0].weight, 0.5);
    assert!(!result.bypasses[0].merged);
}
